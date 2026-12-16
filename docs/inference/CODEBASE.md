# Inference: Code Map

A guide for reading and reviewing the inference code. The Python package is `serving/`. File links open
the file. Design and decisions: [00-overview.md](00-overview.md); what each slice builds: the numbered
specs in this folder.

**Contents:** [1 Big picture](#1-big-picture) · [2 Repo map](#2-repo-map) · [3 Review path](#3-review-path) ·
[4 Files](#4-files) · [5 Who writes what](#5-who-writes-what) · [6 Terms](#6-terms) ·
[7 Common tasks](#7-common-tasks) · [8 Tests](#8-tests) · [9 Verified](#9-verified)

---

## 1. Big picture

A hospital PC runs its private Head and Tail. MedWeave runs the shared Backbone: a gateway on AWS that
every PC connects to, and workers on Modal behind it. Only the cut tensors cross the network; the input
and the prediction stay on the PC.

```
 Hospital PC                          Gateway (AWS)                     Worker (Modal)
 input ─▶ Head ─▶ to_bytes ─▶ make_request ──gRPC, mTLS──▶ checks ──HTTPS──▶ from_bytes ─▶ Backbone
                                                                                            │
 answer ◀─ Tail ◀─ from_bytes ◀─ reply_matches ◀─────────── checks ◀──── make_reply ◀── to_bytes
```

Before anything is served, a training checkpoint becomes a release:

```
 MedWeave:      Backbone checkpoint ─▶ import-backbone --format F ─▶ backbone file, card, contract, backbone-parity.json
 Each hospital: its checkpoint ─▶ import-plugs --format F ─▶ its Head and Tail files (stay there), cards, parity.json
 MedWeave:      cards + parity reports ─▶ assemble ─▶ release.json
```

Every part file is in one of four formats, named on its card: ONNX, `torch.export` (PyTorch), TensorRT
engine, Torch-TensorRT. Each format has one runner class (runs a file) and one exporter (writes one).

Built so far:
- **Slice 01:** the definitions and message helpers named in the first diagram.
- **Slice 02:** the runners, the importers and `assemble`. All four formats pass on an NVIDIA L4; the
  trained checkpoint has gone through the CPU formats only.

The PC client, gateway and worker come in slice 03.

---

## 2. Repo map

```
serving/
  contract/          what things are: tensors, file formats, cards, releases, parity reports, ids         (01, 02)
  wire/              what travels: message helpers, tensor bytes, generated messages                      (01)
  artifacts/         running one part file, checked against its card; one runner class per format         (02)
  importers/         training checkpoint → part files, cards, parity; the only code importing training    (02)
    adapters/        one file per model family; path_cnn.py is the first
    exporters/       one file per file format
  release/           operator tool: assemble (02); publish, withdraw (06)
  worker/            Backbone server on Modal                                                             (03)
  gateway/           the front door on AWS                                                                (03, 04)
  client/            hospital PC client and its queue                                                     (03, 05)
protos/serving/wire/inference.proto    the message definitions (source of inference_pb2.py)
tests/unit/serving/                    tests, one folder per package
docs/inference/                        specs, decisions, progress, this map
```

---

## 3. Review path

Read in this order; each file uses only the ones above it.

| # | Read | To understand |
|---|---|---|
| 1 | [`contract/base.py`](../../serving/contract/base.py) | The one base class: every type is frozen and strict |
| 2 | [`contract/tensors.py`](../../serving/contract/tensors.py) | How a tensor is described, and its size in bytes |
| 3 | [`contract/formats.py`](../../serving/contract/formats.py) | The four file formats and a part file's name |
| 4 | [`contract/cards.py`](../../serving/contract/cards.py) | Model, cut contract, Backbone, Head, Tail, release |
| 5 | [`contract/parity.py`](../../serving/contract/parity.py) | What the two parity reports hold and when they pass |
| 6 | [`contract/serving_manifest.py`](../../serving/contract/serving_manifest.py) | What the gateway serves |
| 7 | [`contract/ids.py`](../../serving/contract/ids.py) | How contracts and releases get ids |
| 8 | [`protos/serving/wire/inference.proto`](../../protos/serving/wire/inference.proto) | The messages on the network |
| 9 | [`wire/tensor_bytes.py`](../../serving/wire/tensor_bytes.py) | Arrays to bytes and back, and the only per-request check |
| 10 | [`wire/messages.py`](../../serving/wire/messages.py) | Building a request and a reply, and matching them |
| 11 | [`artifacts/runner.py`](../../serving/artifacts/runner.py) | The `Runner` interface; the SHA-256 check before any runtime; loading only the format's runner |
| 12 | [`artifacts/onnx_runner.py`](../../serving/artifacts/onnx_runner.py), [`torch_runner.py`](../../serving/artifacts/torch_runner.py), [`tensorrt_runner.py`](../../serving/artifacts/tensorrt_runner.py), [`torch_tensorrt_runner.py`](../../serving/artifacts/torch_tensorrt_runner.py) | One runner class per format, each refusing a file whose inputs or outputs differ from the card |
| 13 | [`artifacts/parts.py`](../../serving/artifacts/parts.py) | Which specs each part gets |
| 14 | [`importers/adapter.py`](../../serving/importers/adapter.py) | What a model family must supply |
| 15 | [`importers/exporters/`](../../serving/importers/exporters/__init__.py) | One exporter per format; `example_inputs` |
| 16 | [`importers/parity.py`](../../serving/importers/parity.py), [`pipeline.py`](../../serving/importers/pipeline.py) | The import steps and the two parity checks, the same for every model and format |
| 17 | [`importers/adapters/path_cnn.py`](../../serving/importers/adapters/path_cnn.py) | The first adapter: everything PathCNN-specific in one file |
| 18 | [`release/assemble.py`](../../serving/release/assemble.py) | How cards and reports become `release.json`, and what is refused |
| 19 | [`tests/unit/serving/importers/conftest.py`](../../tests/unit/serving/importers/conftest.py), then the tests (§8) | A made-up model unlike PathCNN that goes through the same pipeline |

Skip [`wire/inference_pb2.py`](../../serving/wire/inference_pb2.py): it is generated from the `.proto`
(§6).

---

## 4. Files

### `serving/contract/`: definitions (pydantic)

| File | What it does | Look at |
|---|---|---|
| [`base.py`](../../serving/contract/base.py) | Base class for every type: can't change after creation, no silent type conversion, unknown fields refused | `FrozenModel` |
| [`tensors.py`](../../serving/contract/tensors.py) | A tensor's name, number type and shape; shape starts with a batch of 1. `TensorSpecs` = a non-empty list with unique names | `DType`, `TensorSpec`, `TensorSpecs`, `nbytes` |
| [`formats.py`](../../serving/contract/formats.py) | The four file formats and each one's file suffix | `FileFormat`, `part_file_name` |
| [`cards.py`](../../serving/contract/cards.py) | The cards that make up a release. Each part card names its file's format and SHA-256; the Backbone card also names its checkpoint's SHA-256. Cut tensors must be float32. Heads and Tails have a name, any number of inputs or outputs, and a Tail has optional labels per output | `CutContract`, `BackboneCard`, `HeadCard`, `TailCard`, `ReleaseManifest` |
| [`parity.py`](../../serving/contract/parity.py) | `ParityCheck`: largest difference per `role/tensor`, top-label agreement per labelled output, served accuracy against true labels; passes at ≤ 1e-3 and 100%. `PairCheck` also holds the site's `training_accuracy` and passes only when served accuracy is at most 0.01 below it. `BackboneParityReport` holds one check; `PlugParityReport` one `PairCheck` per Head–Tail pair | `ParityCheck.passed`, `PairCheck.passed`, `PARITY_TOLERANCE`, `ACCURACY_TOLERANCE` |
| [`serving_manifest.py`](../../serving/contract/serving_manifest.py) | The release registry nodes follow: per model the latest release and, during a switch-over, the previous one with its end time; per site the class ceiling and fair-share weight; `denied_devices`, the deny list of PC certificate SHA-256s; `version` only grows | `ServedModel`, `SiteRule`, `ServingManifest` |
| [`ids.py`](../../serving/contract/ids.py) | SHA-256 of sorted-key JSON. A release id ignores the release's own id and its creation time | `contract_id`, `release_id` |
| [`__init__.py`](../../serving/contract/__init__.py) | Public names; re-exports pydantic's `ValidationError` | `__all__` |

### `serving/wire/`: what travels

| File | What it does | Look at |
|---|---|---|
| [`tensor_bytes.py`](../../serving/wire/tensor_bytes.py) | Arrays → raw bytes in contract order; bytes → arrays without copying, after checking count and sizes | `to_bytes`, `from_bytes`, `TensorSizeError` |
| [`messages.py`](../../serving/wire/messages.py) | A request gets a fresh UUID; a reply copies the request's ids so the caller can match it | `make_request`, `make_reply`, `reply_matches` |
| [`inference_pb2.py`](../../serving/wire/inference_pb2.py) | **Generated** Python classes for the messages in the `.proto`. Never read or edited | — |
| [`__init__.py`](../../serving/wire/__init__.py) | Public names | `__all__` |

### `serving/artifacts/`: running part files, one runner class per format

| File | What it does | Look at |
|---|---|---|
| [`runner.py`](../../serving/artifacts/runner.py) | The `Runner` interface (`inputs`, `outputs`, `run`). `load_runner` checks the SHA-256, then imports only the runner module for the card's format; a missing runtime library is a plain `ModelFileError` | `Runner`, `RUNNERS`, `load_runner`, `check_declared` |
| [`onnx_runner.py`](../../serving/artifacts/onnx_runner.py) | ONNX Runtime on CPU. Refuses separate weight files (onnxruntime would read them from the working directory) and inputs or outputs whose names, types or shapes differ from the card | `OnnxRunner.load`, `run`, `model_tensors` |
| [`torch_runner.py`](../../serving/artifacts/torch_runner.py) | A `torch.export` file on CPU, without the model's code. The file keeps inputs and outputs by position, so types and shapes are checked in order and names come from the specs. Also wraps a live module as the parity reference | `TorchRunner.load`, `run`, `TORCH_TYPES` |
| [`tensorrt_runner.py`](../../serving/artifacts/tensorrt_runner.py) | A TensorRT engine with TensorRT and cuda-python only. Refuses an engine built for another GPU or TensorRT version; never runs code embedded in an engine; one request at a time; one TensorRT logger per process | `TensorRtRunner.load`, `run`, `LOGGER` |
| [`torch_tensorrt_runner.py`](../../serving/artifacts/torch_tensorrt_runner.py) | A Torch-TensorRT file: `TorchRunner` on the GPU after importing `torch_tensorrt` | `TorchTensorRtRunner` |
| [`parts.py`](../../serving/artifacts/parts.py) | Head = card inputs → contract inputs; Backbone = contract inputs → outputs; Tail = contract outputs → card outputs; each loaded with its card's format | `load_head`, `load_backbone`, `load_tail` |

### `serving/importers/`: checkpoints → release files (the only code importing training)

| File | What it does | Look at |
|---|---|---|
| [`adapter.py`](../../serving/importers/adapter.py) | The interface a model family implements, and the torch form of a Head and a Tail | `Adapter`, `TorchHead`, `TorchTail` |
| [`exporters/__init__.py`](../../serving/importers/exporters/__init__.py) | Exporters by format, each imported only when used | `EXPORTERS`, `export_part` |
| [`exporters/examples.py`](../../serving/importers/exporters/examples.py) | Zero inputs of each spec's exact type and shape, used by every exporter | `example_inputs` |
| [`exporters/onnx_exporter.py`](../../serving/importers/exporters/onnx_exporter.py) | One ONNX file (opset 23) with the weights inside, names from the specs | `export_onnx` |
| [`exporters/torch_exporter.py`](../../serving/importers/exporters/torch_exporter.py) | One `torch.export` file | `export_torch` |
| [`exporters/tensorrt_exporter.py`](../../serving/importers/exporters/tensorrt_exporter.py) | ONNX export → TensorRT engine, TF32 off. A uint8 input must go straight into a cast (TensorRT's rule) | `export_tensorrt` |
| [`exporters/torch_tensorrt_exporter.py`](../../serving/importers/exporters/torch_tensorrt_exporter.py) | Torch-TensorRT compile of a GPU copy, FP32, TF32 off, saved as one `torch.export` file | `export_torch_tensorrt` |
| [`parity.py`](../../serving/importers/parity.py) | A `Stage` per role (reference runner, served runner); `compare` runs both chains, keeps the largest difference per `role/tensor` and, given true labels, the served chain's accuracy; `cut_samples` are the fixed random Backbone inputs | `Stage`, `compare`, `cut_samples` |
| [`pipeline.py`](../../serving/importers/pipeline.py) | The two import steps and the files they write. `import_plugs` refuses any Backbone checkpoint but the card's, and checks plugs with the PyTorch Backbone in both chains | `import_backbone`, `import_plugs`, `import_head`, `import_tail` |
| [`adapters/__init__.py`](../../serving/importers/adapters/__init__.py) | Adapters by name | `ADAPTERS`, `find_adapter` |
| [`adapters/path_cnn.py`](../../serving/importers/adapters/path_cnn.py) | PathCNN v1 (GroupNorm): built with training's `build_*` functions; one adapter per training pipeline (`path_cnn_v1-group`: ÷255, distributed training; `path_cnn_v1-group-experiment`: ÷127.5 − 1 through the experiment runner's own function); Tail softmax inside | `PathCnnAdapter`, `DISTRIBUTED`, `EXPERIMENT`, `ImageHead`, `ProbabilityTail` |
| [`__main__.py`](../../serving/importers/__main__.py) | `import-backbone` and `import-plugs` commands, `--format` (default `onnx`) | `main` |

### `serving/release/`: operator tool (no torch)

| File | What it does | Look at |
|---|---|---|
| [`assemble.py`](../../serving/release/assemble.py) | Reads only JSON. Refuses a missing, stale or failed Backbone parity report, cards made for another Backbone or contract, misfiled cards, a site without a Head or Tail, duplicate names, and a missing, stale or failed plug parity report | `assemble`, `check_backbone_parity`, `check_cards`, `check_parity` |
| [`__main__.py`](../../serving/release/__main__.py) | `assemble` command; writes `release.json` | `main` |

### The regional-node build: `serving/node/`, `serving/worker/`, `serving/client/`, `serving/pki/`, `serving/harness/`

Built on `feature/inference-node` (DECISIONS 2026-12-16, "Serving runs on a regional node per region"). Rows
marked **new** or **changed** were added for the MVP on 2026-12-16; the others describe that build as it is.

| File | What it owns | Key names |
|---|---|---|
| [`node/service.py`](../../serving/node/service.py) | **changed:** the node's gRPC services; checks the caller (device certificate), the deny list, entitlement and sizes before any worker is called, schedules, places, checks the reply | `InferenceService`, `PeeringService` |
| [`node/identity.py`](../../serving/node/identity.py) | **new:** who is calling, from the proved certificate only: unit `device` with one DNS name (the site) is a hospital PC, its SHA-256 the device id; unit `peer` is a neighbour. Nothing else passes as a hospital | `Caller`, `device_caller`, `peer_caller` |
| [`node/catalog.py`](../../serving/node/catalog.py) | **changed:** the serving manifest read as "which releases may this site use now", site ceilings and weights, and `denied(device_id)`; one manifest snapshot per call | `Catalog`, `Offer` |
| [`node/registry.py`](../../serving/node/registry.py) | **new:** follows the serving manifest file; a higher version replaces the catalog's while the node runs; an older or unreadable file keeps the last good one | `ManifestFollower` |
| [`node/scheduler.py`](../../serving/node/scheduler.py) | Request classes, fair share, admission, retry-after | `Scheduler`, `Policy` |
| [`node/backends.py`](../../serving/node/backends.py) | Where the Backbone work goes; `Placement` picks backends in order | `Backend`, `Placement`, `OwnWorkers` |
| [`node/peering.py`](../../serving/node/peering.py), [`health.py`](../../serving/node/health.py) | Neighbours, their load reports, forwarding; whether own workers are worth trying | `Peers`, `Health` |
| [`node/server.py`](../../serving/node/server.py), [`tls.py`](../../serving/node/tls.py), [`__main__.py`](../../serving/node/__main__.py) | **changed (`__main__`):** start the gRPC server with mutual TLS; the CLI also starts the manifest follower (`--manifest-interval`) | `start`, `Tls` |
| [`pki/authority.py`](../../serving/pki/authority.py), [`__main__.py`](../../serving/pki/__main__.py) | **changed:** the inference CA; **one certificate per hospital PC** (`issue-device <authority> <site> <pc>`, CN the PC, DNS name the site, unit `device`), node and peer certificates | `create_authority`, `issue_device`, `issue_node`, `issue_peer` |
| [`worker/app.py`](../../serving/worker/app.py), [`batching.py`](../../serving/worker/batching.py) | The Backbone worker over HTTP, one release; opt-in request grouping | `create_app`, `Batcher` |
| [`client/client.py`](../../serving/client/client.py), [`durable.py`](../../serving/client/durable.py), [`store.py`](../../serving/client/store.py) | The PC client (Head, send cut tensors, Tail, ordered failover); the durable SQLite queue | `InferenceClient`, `DurableClient` |
| [`harness/`](../../serving/harness/) | Real processes behind fault-injecting proxies, open-loop load, result tables | `python -m serving.harness` |

### Outside `serving/`

| File | What it does |
|---|---|
| [`protos/serving/wire/inference.proto`](../../protos/serving/wire/inference.proto) | The messages: `ForwardRequest`, `ForwardReply`, `StatusReply`, `ReleaseStatus`, and the `Inference` service |
| [`protos/README.md`](../../protos/README.md) | The command that regenerates `inference_pb2.py` |
| [`requirements.txt`](../../requirements.txt) | `pydantic`, `onnxruntime`, `onnx`, `onnxscript`, each with a reason line. `tensorrt`, `cuda-python` and `torch-tensorrt` are pinned in the GPU worker image (03), not here: they do not install on macOS |

---

## 5. Who writes what

| Object | Defined in | Written by | Travels | Read by |
|---|---|---|---|---|
| Backbone file, `BackboneCard`, `CutContract` | `cards.py` | `import-backbone` (MedWeave) | card and contract to hospitals; file to workers | `import-plugs`, `assemble`, worker (03) |
| `BackboneParityReport` | `parity.py` | `import-backbone` (MedWeave) | stays with MedWeave | `assemble` |
| Backbone checkpoint | training | training | to hospitals, for their parity check | `import-plugs` (refused unless its SHA-256 is the card's) |
| Head and Tail files | — | `import-plugs` (each hospital) | never leave the hospital | client (03) |
| `HeadCard`, `TailCard`, `PlugParityReport` | `cards.py`, `parity.py` | `import-plugs` (each hospital) | cards and report to MedWeave | `assemble` |
| `ReleaseManifest` (`release.json`) | `cards.py` | `assemble` (MedWeave) | to workers and hospital PCs | worker at start, client when it loads a release (03) |
| `ServingManifest` | `serving_manifest.py` | release tool (06) | AWS SSM parameter | gateway (03) |
| `ForwardRequest` | `.proto`; `make_request` | client (03) | PC → gateway → worker | gateway, worker |
| `ForwardReply` | `.proto`; `make_reply` | worker (03) | worker → gateway → PC | gateway, client |
| `ReleaseStatus` | `.proto` | gateway (03) | gateway → PC | client (03, 05) |

Release folder:

```
<release>/release.json                                              assemble
<release>/backbone.<suffix>, backbone.json, contract.json           import-backbone
<release>/backbone-parity.json                                      import-backbone
<release>/plugs/<site>/heads/<name>.<suffix>, <name>.json           import-plugs (the part file stays at the hospital)
<release>/plugs/<site>/tails/<name>.<suffix>, <name>.json
<release>/plugs/<site>/parity.json                                  import-plugs

suffix: .onnx (ONNX), .pt2 (torch.export, Torch-TensorRT), .engine (TensorRT)
```

---

## 6. Terms

| Term | Meaning |
|---|---|
| **Cut contract** | The tensors the Backbone takes in and gives back: names, order, number type, shape. Fixed per release, so requests carry only bytes |
| **Release** | One servable version of a model: its Backbone and every hospital's Heads and Tails, described by cards in `release.json` |
| **Plug** | A Head or a Tail. A site can have several of each (input types, tasks), told apart by name. A plug is complete: the Head takes the input as the app has it, the Tail returns the final answer |
| **Adapter** | The one file per model family that the importer needs: how to build the parts from training's code, what the plugs take in and give out, and parity samples. Its name is training's `RunManifest.adapter` |
| **Parity** | The same samples through the PyTorch parts and through the served files; the largest difference per tensor and the top-label agreement. The gate is 1e-3 and 100%. MedWeave checks the Backbone file on fixed random cut tensors; each hospital checks its plugs with the PyTorch Backbone in both chains |
| **File format** | How a part is stored, named on its card: ONNX, `torch.export`, TensorRT engine or Torch-TensorRT |
| **Runner** | The class that runs one file format; every runner has `inputs`, `outputs` and `run(arrays)` |
| **ONNX** | A file format for a model's computation and weights. onnxruntime runs it without torch |
| **`torch.export` file** | PyTorch's saved form of a model's computation and weights; runs with torch but without the model's code. torch opens it with pickle, so its SHA-256 is checked first |
| **TensorRT engine** | NVIDIA's compiled form of a model for one GPU type and TensorRT version |
| **Torch-TensorRT** | A `torch.export` file in which TensorRT engines run the operations they support and PyTorch the rest |
| **Content id** | SHA-256 of an object's JSON. Same content, same id |
| **Protobuf** | Google's compact binary message format. Messages are written in a `.proto` file; a tool turns that into Python |
| **Generated file** (`*_pb2.py`) | Python written by that tool (`protoc`) from the `.proto`. Read the `.proto` instead; a test fails if the generated file is out of date |
| **gRPC** | Calling a function on another machine with protobuf messages over HTTP/2. The PC calls `Forward` on the gateway. Used from slice 03 |
| **pydantic** | Library for typed data classes that validate their input and read and write JSON |

---

## 7. Common tasks

| Task | How |
|---|---|
| Run the tests | `venv/bin/python -m pytest tests/unit/serving` |
| Import the Backbone | `python -m serving.importers import-backbone --adapter path_cnn_v1-group --format onnx --model pathmnist --checkpoint backbone_best.pt --release <folder>` (exits 1 if parity fails) |
| Import a hospital's plugs | `python -m serving.importers import-plugs --adapter path_cnn_v1-group --format onnx --site inst-1 --checkpoint inst-1_best.pt --backbone-checkpoint backbone_best.pt --data pathmnist.npz --release <folder> --training-accuracy 0.8171` (the adapter must match the training pipeline; exits 1 if parity or the accuracy check fails) |
| Build `release.json` | `python -m serving.release assemble <folder> --criticality routine` |
| Add a model family | Write `serving/importers/adapters/<family>.py` implementing `Adapter` (see `conftest.py` in `tests/unit/serving/importers/` for a small example) and add it to `ADAPTERS`. Nothing else changes |
| Add a file format | Add it to `FileFormat` and `FILE_SUFFIXES`; write one runner class in `serving/artifacts/` (with `load` and `run`) and one exporter in `serving/importers/exporters/`; add one entry to `RUNNERS` and to `EXPORTERS`; allow its library in `test_import_rules.py`. Nothing else changes |
| Change a message | Edit `protos/serving/wire/inference.proto`, run the command in [`protos/README.md`](../../protos/README.md), commit both files |
| Add a field to a card | Add it in `cards.py`. Release ids change, because they cover every card |
| Read a release from disk | `ReleaseManifest.model_validate_json(path.read_text())` |

---

## 8. Tests

| File | Proves |
|---|---|
| [`conftest.py`](../../tests/unit/serving/conftest.py) | Builds a PathCNN v1 release (2 hospitals, 9 classes) and a serving manifest for the tests |
| [`contract/test_tensors.py`](../../tests/unit/serving/contract/test_tensors.py) | 25,088 bytes each way for PathCNN v1; bytes per value for uint8 and int64; bad shapes refused |
| [`contract/test_cards.py`](../../tests/unit/serving/contract/test_cards.py) | Contract refuses an empty side, a uint8 cut tensor, duplicate names; a two-input int64 Head and an unlabelled embedding Tail are valid; bad labels refused; release JSON round trip |
| [`contract/test_serving_manifest.py`](../../tests/unit/serving/contract/test_serving_manifest.py) | `previous` needs its end time; unique models and release ids; JSON round trip |
| [`contract/test_ids.py`](../../tests/unit/serving/contract/test_ids.py) | Key order doesn't change an id; a tensor or order change does; a release id ignores the time |
| [`wire/test_tensor_bytes.py`](../../tests/unit/serving/wire/test_tensor_bytes.py) | Exact round trip, contract order, no copy, wrong count or size refused |
| [`wire/test_messages.py`](../../tests/unit/serving/wire/test_messages.py) | Fresh request ids; a reply matches only its own request |
| [`wire/test_generated_code.py`](../../tests/unit/serving/wire/test_generated_code.py) | `inference_pb2.py` equals a fresh generation; messages have only the listed fields |
| [`artifacts/test_load_runner.py`](../../tests/unit/serving/artifacts/test_load_runner.py) | A wrong SHA-256 is refused before any runtime reads the file, for every format; a format whose runtime is not installed is refused plainly; loading and running an ONNX part in a fresh process imports no torch or TensorRT |
| [`artifacts/test_onnx_runner.py`](../../tests/unit/serving/artifacts/test_onnx_runner.py) | Runs a matching file; refuses non-ONNX bytes, separate weight files even from the working directory, and other names, types or shapes; one session on 8 threads |
| [`artifacts/test_torch_runner.py`](../../tests/unit/serving/artifacts/test_torch_runner.py) | A `torch.export` file (uint8 and int64 inputs, two outputs) runs exactly like its module and takes output names from the specs; refuses another input order, input type, output shape or output count, bytes that are not a `torch.export` file, and a batch of 2 |
| [`test_file_formats.py`](../../tests/unit/serving/test_file_formats.py) | Every format has a runner class and an exporter function that exist (checked without importing them); part file names carry their format's suffix |
| [`importers/conftest.py`](../../tests/unit/serving/importers/conftest.py) | A made-up adapter: two-input Head (float32 + int64), Tail with labelled classes and an unlabelled score. The `file_format` fixture runs a test once per format, skipping the TensorRT formats without an NVIDIA GPU and their libraries |
| [`importers/test_compare.py`](../../tests/unit/serving/importers/test_compare.py) | `compare` shows a drifting stage in its own key and in later stages; counts top-label disagreements; compares integer outputs without wrapping around; refuses an empty sample stream; cut samples are fixed float32 tensors |
| [`importers/test_import_pipeline.py`](../../tests/unit/serving/importers/test_import_pipeline.py) | In every format: that model goes through import, both parity checks and `assemble`, and its files run as a chain from their cards. A hospital may use another format than the Backbone. Another Backbone checkpoint is refused before anything is written. A Head, Backbone or Tail file that computes something else fails its own check and `assemble` |
| [`importers/test_pathcnn_adapter.py`](../../tests/unit/serving/importers/test_pathcnn_adapter.py) | In every format, an untrained PathCNN becomes a passing release; the Head prepares images exactly like training; the Tail returns probabilities; unknown adapters and checkpoints that do not fit (including another split point) are refused |
| [`release/test_assemble.py`](../../tests/unit/serving/release/test_assemble.py) | Rebuilds the fixture release exactly; refuses 12 kinds of broken folder, including a missing, stale or failed Backbone parity report |
| [`test_import_rules.py`](../../tests/unit/serving/test_import_rules.py) | `contract/` needs only stdlib and pydantic; only `importers/` imports training code; each runtime library is imported only by its own runner or exporter |

---

## 9. Verified

| Path | Status |
|---|---|
| Slices 01–02: definitions, messages, runners, importers, `assemble` | ✓ 94 tests pass, 6 GPU variants skipped, macOS, Python 3.14.8 (2026-12-05); breaking each of 15 rules made a test fail; not yet run in CI |
| Test checkpoint → release (`path_cnn_v1-group`, 4 sites), ONNX and `torch.export` | ✓ 2026-12-05: releases `74b86bcac8d2` (ONNX) and `857253d61564` (`torch.export`); every site 7,180 test images, 100% same top label; largest difference 6.4e-5 (ONNX), 0 (`torch.export`) |
| All four formats on a GPU | ✓ 2026-12-05, NVIDIA L4 on Modal (one-off): 98 tests pass; untrained PathCNN within 6e-6 of PyTorch in every format, 100% same top label. Synthetic data only; the trained checkpoint in a TensorRT format waits for 03 |
| PC → gateway → worker | ✗ not built (03) |

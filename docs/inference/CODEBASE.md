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
 MedWeave:      Backbone checkpoint ─▶ import-backbone ─▶ backbone.onnx, backbone.json, contract.json
 Each hospital: its checkpoint ─▶ import-plugs ─▶ its Heads and Tails (.onnx stay there), cards, parity.json
 MedWeave:      cards + parity reports ─▶ assemble ─▶ release.json
```

Built so far:
- **Slice 01:** the definitions and message helpers named in the first diagram.
- **Slice 02:** running ONNX files, the importers and `assemble`.

The PC client, gateway and worker come in slice 03.

---

## 2. Repo map

```
serving/
  contract/          what things are: tensors, cards, releases, parity reports, the serving manifest, ids  (01, 02)
  wire/              what travels: message helpers, tensor bytes, generated messages                      (01)
  artifacts/         running one ONNX file, checked against its card; no torch                            (02)
  importers/         training checkpoint → ONNX files, cards, parity; the only code importing torch        (02)
    adapters/        one file per model family; path_cnn.py is the first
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
| 3 | [`contract/cards.py`](../../serving/contract/cards.py) | Model, cut contract, Backbone, Head, Tail, release |
| 4 | [`contract/parity.py`](../../serving/contract/parity.py) | What a parity report holds and when it passes |
| 5 | [`contract/serving_manifest.py`](../../serving/contract/serving_manifest.py) | What the gateway serves |
| 6 | [`contract/ids.py`](../../serving/contract/ids.py) | How contracts and releases get ids |
| 7 | [`protos/serving/wire/inference.proto`](../../protos/serving/wire/inference.proto) | The messages on the network |
| 8 | [`wire/tensor_bytes.py`](../../serving/wire/tensor_bytes.py) | Arrays to bytes and back, and the only per-request check |
| 9 | [`wire/messages.py`](../../serving/wire/messages.py) | Building a request and a reply, and matching them |
| 10 | [`artifacts/onnx_model.py`](../../serving/artifacts/onnx_model.py), [`parts.py`](../../serving/artifacts/parts.py) | Loading an ONNX file safely; which specs each part gets |
| 11 | [`importers/adapter.py`](../../serving/importers/adapter.py) | What a model family must supply |
| 12 | [`importers/export.py`](../../serving/importers/export.py), [`parity.py`](../../serving/importers/parity.py), [`pipeline.py`](../../serving/importers/pipeline.py) | The import steps, the same for every model |
| 13 | [`importers/adapters/path_cnn.py`](../../serving/importers/adapters/path_cnn.py) | The first adapter: everything PathCNN-specific in one file |
| 14 | [`release/assemble.py`](../../serving/release/assemble.py) | How cards and reports become `release.json`, and what is refused |
| 15 | [`tests/unit/serving/importers/conftest.py`](../../tests/unit/serving/importers/conftest.py), then the tests (§8) | A made-up model unlike PathCNN that goes through the same pipeline |

Skip [`wire/inference_pb2.py`](../../serving/wire/inference_pb2.py): it is generated from the `.proto`
(§6).

---

## 4. Files

### `serving/contract/`: definitions (pydantic)

| File | What it does | Look at |
|---|---|---|
| [`base.py`](../../serving/contract/base.py) | Base class for every type: can't change after creation, no silent type conversion, unknown fields refused | `FrozenModel` |
| [`tensors.py`](../../serving/contract/tensors.py) | A tensor's name, number type and shape; shape starts with a batch of 1. `TensorSpecs` = a non-empty list with unique names | `DType`, `TensorSpec`, `TensorSpecs`, `nbytes` |
| [`cards.py`](../../serving/contract/cards.py) | The cards that make up a release. Cut tensors must be float32. Heads and Tails have a name, any number of inputs or outputs, and a Tail has optional labels per output | `CutContract`, `HeadCard`, `TailCard`, `ReleaseManifest` |
| [`parity.py`](../../serving/contract/parity.py) | One check per Head–Tail pair: largest difference per tensor, top-label agreement per labelled output. Passes at ≤ 1e-3 and 100% agreement | `ParityReport.passed`, `PARITY_TOLERANCE` |
| [`serving_manifest.py`](../../serving/contract/serving_manifest.py) | Per model: the latest release and, during a switch-over, the previous one with its end time | `ServedModel`, `ServingManifest` |
| [`ids.py`](../../serving/contract/ids.py) | SHA-256 of sorted-key JSON. A release id ignores the release's own id and its creation time | `contract_id`, `release_id` |
| [`__init__.py`](../../serving/contract/__init__.py) | Public names; re-exports pydantic's `ValidationError` | `__all__` |

### `serving/wire/`: what travels

| File | What it does | Look at |
|---|---|---|
| [`tensor_bytes.py`](../../serving/wire/tensor_bytes.py) | Arrays → raw bytes in contract order; bytes → arrays without copying, after checking count and sizes | `to_bytes`, `from_bytes`, `TensorSizeError` |
| [`messages.py`](../../serving/wire/messages.py) | A request gets a fresh UUID; a reply copies the request's ids so the caller can match it | `make_request`, `make_reply`, `reply_matches` |
| [`inference_pb2.py`](../../serving/wire/inference_pb2.py) | **Generated** Python classes for the messages in the `.proto`. Never read or edited | — |
| [`__init__.py`](../../serving/wire/__init__.py) | Public names | `__all__` |

### `serving/artifacts/`: running ONNX files (no torch)

| File | What it does | Look at |
|---|---|---|
| [`onnx_model.py`](../../serving/artifacts/onnx_model.py) | Checks the SHA-256, refuses separate weight files (onnxruntime would read them from the working directory), refuses inputs or outputs that differ from the card, then runs on CPU | `OnnxModel.load`, `run`, `model_tensors` |
| [`parts.py`](../../serving/artifacts/parts.py) | Head = card inputs → contract inputs; Backbone = contract inputs → outputs; Tail = contract outputs → card outputs | `load_head`, `load_backbone`, `load_tail` |

### `serving/importers/`: checkpoints → release files (the only torch code)

| File | What it does | Look at |
|---|---|---|
| [`adapter.py`](../../serving/importers/adapter.py) | The interface a model family implements, and the torch form of a Head and a Tail | `Adapter`, `TorchHead`, `TorchTail` |
| [`export.py`](../../serving/importers/export.py) | torch module → one ONNX file (opset 23) with the weights inside, names from the specs | `export_onnx` |
| [`parity.py`](../../serving/importers/parity.py) | Runs each sample through the torch chain and the ONNX chain and keeps the largest differences | `Part`, `check_chain` |
| [`pipeline.py`](../../serving/importers/pipeline.py) | The two import steps and the files they write | `import_backbone`, `import_plugs` |
| [`adapters/__init__.py`](../../serving/importers/adapters/__init__.py) | Adapters by name | `ADAPTERS`, `find_adapter` |
| [`adapters/path_cnn.py`](../../serving/importers/adapters/path_cnn.py) | PathCNN v1 (GroupNorm): built with training's `build_*` functions; Head ÷255 inside, Tail softmax inside | `PathCnnAdapter`, `ImageHead`, `ProbabilityTail` |
| [`__main__.py`](../../serving/importers/__main__.py) | `import-backbone` and `import-plugs` commands | `main` |

### `serving/release/`: operator tool (no torch)

| File | What it does | Look at |
|---|---|---|
| [`assemble.py`](../../serving/release/assemble.py) | Reads only JSON. Refuses cards made for another Backbone or contract, misfiled cards, a site without a Head or Tail, duplicate names, and a missing, stale or failed parity report | `assemble`, `check_cards`, `check_parity` |
| [`__main__.py`](../../serving/release/__main__.py) | `assemble` command; writes `release.json` | `main` |

### Outside `serving/`

| File | What it does |
|---|---|
| [`protos/serving/wire/inference.proto`](../../protos/serving/wire/inference.proto) | The messages: `ForwardRequest`, `ForwardReply`, `StatusReply`, `ReleaseStatus`, and the `Inference` service |
| [`protos/README.md`](../../protos/README.md) | The command that regenerates `inference_pb2.py` |
| [`requirements.txt`](../../requirements.txt) | `pydantic`, `onnxruntime`, `onnx`, `onnxscript`, each with a reason line |

---

## 5. Who writes what

| Object | Defined in | Written by | Travels | Read by |
|---|---|---|---|---|
| `backbone.onnx`, `BackboneCard`, `CutContract` | `cards.py` | `import-backbone` (MedWeave) | to hospitals (for parity) and workers | `import-plugs`, `assemble`, worker (03) |
| Head and Tail `.onnx` files | — | `import-plugs` (each hospital) | never leave the hospital | client (03) |
| `HeadCard`, `TailCard`, `ParityReport` | `cards.py`, `parity.py` | `import-plugs` (each hospital) | cards and report to MedWeave | `assemble` |
| `ReleaseManifest` (`release.json`) | `cards.py` | `assemble` (MedWeave) | to workers and hospital PCs | worker at start, client when it loads a release (03) |
| `ServingManifest` | `serving_manifest.py` | release tool (06) | AWS SSM parameter | gateway (03) |
| `ForwardRequest` | `.proto`; `make_request` | client (03) | PC → gateway → worker | gateway, worker |
| `ForwardReply` | `.proto`; `make_reply` | worker (03) | worker → gateway → PC | gateway, client |
| `ReleaseStatus` | `.proto` | gateway (03) | gateway → PC | client (03, 05) |

Release folder:

```
<release>/release.json                                   assemble
<release>/backbone.onnx, backbone.json, contract.json    import-backbone
<release>/plugs/<site>/heads/<name>.onnx, <name>.json    import-plugs (.onnx stays at the hospital)
<release>/plugs/<site>/tails/<name>.onnx, <name>.json
<release>/plugs/<site>/parity.json
```

---

## 6. Terms

| Term | Meaning |
|---|---|
| **Cut contract** | The tensors the Backbone takes in and gives back: names, order, number type, shape. Fixed per release, so requests carry only bytes |
| **Release** | One servable version of a model: its Backbone and every hospital's Heads and Tails, described by cards in `release.json` |
| **Plug** | A Head or a Tail. A site can have several of each (input types, tasks), told apart by name. A plug is complete: the Head takes the input as the app has it, the Tail returns the final answer |
| **Adapter** | The one file per model family that the importer needs: how to build the parts from training's code, what the plugs take in and give out, and parity samples. Its name is training's `RunManifest.adapter` |
| **Parity** | The same samples through torch and through the ONNX files; the largest difference per tensor and the top-label agreement. The gate is 1e-3 and 100% |
| **ONNX** | A file format for a model's computation and weights. onnxruntime runs it without torch |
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
| Import the Backbone | `python -m serving.importers import-backbone --adapter path_cnn_v1-group --model pathmnist --checkpoint backbone_best.pt --release <folder>` |
| Import a hospital's plugs | `python -m serving.importers import-plugs --adapter path_cnn_v1-group --site inst-1 --checkpoint inst-1_best.pt --backbone-checkpoint backbone_best.pt --data pathmnist.npz --release <folder>` (exits 1 if parity fails) |
| Build `release.json` | `python -m serving.release assemble <folder> --criticality routine` |
| Add a model family | Write `serving/importers/adapters/<family>.py` implementing `Adapter` (see `conftest.py` in `tests/unit/serving/importers/` for a small example) and add it to `ADAPTERS`. Nothing else changes |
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
| [`artifacts/test_onnx_model.py`](../../tests/unit/serving/artifacts/test_onnx_model.py) | Runs a matching file; refuses a wrong SHA-256 before parsing, separate weight files even from the working directory, and other names, types or shapes; one session on 8 threads |
| [`importers/conftest.py`](../../tests/unit/serving/importers/conftest.py) | A made-up adapter: two-input Head (float32 + int64), Tail with labelled classes and an unlabelled score |
| [`importers/test_import_pipeline.py`](../../tests/unit/serving/importers/test_import_pipeline.py) | That model goes through import, parity and `assemble` unchanged, and its files run as a chain from their cards |
| [`importers/test_pathcnn_adapter.py`](../../tests/unit/serving/importers/test_pathcnn_adapter.py) | An untrained PathCNN becomes a passing release; the Head prepares images exactly like training; the Tail returns probabilities; unknown adapters and checkpoints that do not fit (including another split point) are refused |
| [`release/test_assemble.py`](../../tests/unit/serving/release/test_assemble.py) | Rebuilds the fixture release exactly; refuses 9 kinds of broken folder |
| [`test_import_rules.py`](../../tests/unit/serving/test_import_rules.py) | `contract/` needs only stdlib and pydantic; only `importers/` imports torch or training code |

---

## 9. Verified

| Path | Status |
|---|---|
| Slices 01–02: definitions, messages, ONNX files, importers, `assemble` | ✓ 54 tests, macOS, Python 3.14.8 (2026-12-04); breaking each of 11 slice 02 rules made a test fail; not yet run in CI |
| Test checkpoint → release (`path_cnn_v1-group`, 4 sites) | ✓ 2026-12-04: release `9de0908b64a4`; every site 7,180 test images, 100% same top label, largest difference 6.4e-5 (inst-3); about 12 s per site on CPU |
| PC → gateway → worker | ✗ not built (03) |

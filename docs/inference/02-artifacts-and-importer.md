# 02 — Artifacts and importers

**Status:** built on `feature/inference` · Grounded at `970e971` · Security-sensitive:
yes (loads model files) · Not gated · Depends on: 01.

## Goal

Turn a trained checkpoint of a MedWeave model into release files that serving runs without torch. One
pipeline does this for every model. What is specific to one model lives in one **adapter** file. PathCNN
v1 is the first adapter.

## What is shared and what each model supplies

| Shared by every model (pipeline) | Supplied by the model's adapter |
|---|---|
| Export a torch module to one ONNX file with its weights inside | Build the Head, Backbone and Tail with training's code, then load the checkpoint's weights into them |
| Run ONNX files (`OnnxModel`) | What a Head takes in and what it does first (e.g. a uint8 image, ÷255) |
| Parity check: ONNX against torch on every tensor | What a Tail gives out (probabilities, a score, an embedding) and its labels, if any |
| Cards, parity report, `assemble` | Held-out sample inputs for the parity check |

Adding a model means writing one adapter file and adding one line to `ADAPTERS`. The pipeline,
workers, gateway, wire and client stay unchanged.

## Plugs are complete (rule for every adapter)

- A **Head** takes the input as the hospital's app has it: one or more named tensors of `float32`,
  `uint8` or `int64`. It returns the cut tensors.
- A **Tail** takes the Backbone's output and returns the final answer: one or more named tensors, each
  with optional labels.
- Everything in between (preprocessing, softmax, normalising) is part of the plug. Nothing else on the
  PC knows about it.
- **PathCNN v1:** the Head takes uint8 `image [1, 28, 28, 3]`, puts channels first, ÷255 (as training's
  `to_model_inputs`, `institution_data/batches.py:32-33`), then runs the Head. The Tail runs the Tail,
  then softmax, and returns `probabilities [1, 9]` labelled with the 9 PathMNIST classes. One Head
  (`tile`) and one Tail (`tissue-class`) per site.

## `serving/artifacts/` (onnxruntime and onnx, no torch)

| File | Contents |
|---|---|
| `onnx_model.py` | `OnnxModel.load(data, sha256, inputs, outputs)` and `run(arrays) -> dict[str, ndarray]` |
| `parts.py` | `load_backbone(card, contract, data)`, `load_head(card, contract, data)`, `load_tail(card, contract, data)`. Each passes the right specs to `OnnxModel.load`: Head = card inputs → contract inputs; Backbone = contract inputs → contract outputs; Tail = contract outputs → card outputs |

`OnnxModel.load` checks, in order:

1. The SHA-256 of `data` equals `sha256`, before anything parses the file.
2. No tensor in the file (initializers, constants, subgraphs, functions) points to a separate data file.
   This has to be checked: onnxruntime reads such a file from the working directory even when the model
   is given as bytes (measured 2026-12-04, onnxruntime 1.32.0).
3. The session is built from the bytes with basic graph optimisation, which ONNX Runtime documents as
   not changing results, and no custom-op library.
4. The model's declared inputs and outputs (names, number types, shapes) equal the given specs.

Runs on CPU. The GPU option (CUDA provider, TF32 off) is added with the first GPU worker; PathCNN
workers run on CPU (03). One session can run on several threads at once (tested with 8).

## `serving/importers/` (the only code that imports torch or training packages)

| File | Job |
|---|---|
| `adapter.py` | The `Adapter` interface below, `TorchHead`, `TorchTail`, `ImporterError` |
| `export.py` | torch module and specs → single-file ONNX bytes: `torch.onnx.export(dynamo=True, opset_version=23)`, bytes taken from the in-memory model, because saving to disk puts the weights in a separate `.onnx.data` file (measured). Input and output names come from the specs |
| `parity.py` | Runs each sample through the torch chain and the ONNX chain for one Head–Tail pair → `ParityCheck` |
| `pipeline.py` | `import_backbone` and `import_plugs`: the two steps and the files they write |
| `adapters/` | `ADAPTERS` by name, `find_adapter`, and `path_cnn.py`, the first adapter (`path_cnn_v1-group`) |
| `__main__.py` | The `import-backbone` and `import-plugs` commands |

**The adapter interface**

```python
class Adapter(Protocol):
    name: str
    contract: CutContract
    def load_backbone(self, checkpoint: Path) -> nn.Module: ...
    def load_heads(self, checkpoint: Path) -> list[TorchHead]: ...
    def load_tails(self, checkpoint: Path) -> list[TorchTail]: ...
    def samples(self, head_name: str, data: Path) -> Iterator[dict[str, np.ndarray]]: ...
```

- `TorchHead(name, module, inputs)` and `TorchTail(name, module, outputs, labels)` are complete plugs
  in torch form. Their fields become the Head and Tail cards.
- A module's `forward` takes its inputs in spec order and returns one tensor, or a tuple in output
  order.
- `name` is the adapter name training records for a run (`RunManifest.adapter`;
  `coordinator/session/driver.py:127` uses `path_cnn_v1-group`). This ties a release back to the run
  that trained it.
- Modules come back in evaluation mode with their weights loaded. Checkpoints are read with
  `weights_only=True`.

**The PathCNN adapter** calls training's own functions, so it cannot drift from what was trained:

- **Structure:** `path_cnn_v1_config(norm="group")` (`split_learning/path_cnn.py:34`), the same value
  as training's `MODEL_CONFIG` (`coordinator/engine/turn.py:19`). It builds the parts with `build_head`,
  `build_backbone` and `build_tail` (`split_learning/head.py:30`, `backbone.py:36`, `tail.py:50`).
- **Weights:** loaded with `read_backbone_checkpoint` (`split_learning/checkpoint.py:82`), and with
  `read_checkpoint` (`:53`) for the `head` and `tail` entries, then `load_module_state` (`:32`).
- **Labels:** `CLASS_NAMES` (`institution_data/pathmnist.py:30`).
- **Samples:** the test split of a PathMNIST `.npz` file (`load_split`).

If training ever changes the split point under the same adapter name, loading the weights fails with a
shape error. It never fails silently (tested). Parity cannot catch a preprocessing mistake, because both
chains use the same wrapped Head. A test therefore compares the served Head with training's
`to_model_inputs` path directly.

## `serving/release/assemble.py` (no torch)

`python -m serving.release assemble <release> --criticality <class>` builds `release.json` from the cards
and parity reports. It reads only JSON, so plug files don't need to be in the folder. It refuses the
release unless:

- the Backbone card names the folder's contract;
- every Head and Tail card is in its own site's folder and has the Backbone card's SHA-256 and contract
  id;
- every site has at least one Head and one Tail, and no two Heads or two Tails at a site share a name;
- every site has a passed parity report that matches its cards and covers each of its Head–Tail pairs.

`release_id` is then computed as in 01. Slice 06 adds `publish` and `withdraw` next to it.

## Parity

`ParityReport` (pydantic, `serving/contract/parity.py`) holds `site_id`, the SHA-256 of the Backbone and
of each plug, and one `ParityCheck` per Head–Tail pair. Each check holds:
- the number of samples;
- the largest absolute difference per tensor, keyed `head/…`, `backbone/…`, `tail/…`;
- the top-label agreement per labelled output.

The gate is the same for every model, on the adapter's held-out samples for each Head:

| Check | Pass |
|---|---|
| Every cut tensor and every Tail output | Largest absolute difference ≤ 1e-3 |
| Every labelled output | Same top label as torch on 100% of samples |
| Unlabelled outputs (scores, embeddings) | Checked on values only |

## Commands and files

Plug files never leave their hospital:

| Command | Run by | Writes |
|---|---|---|
| `python -m serving.importers import-backbone --adapter <name> --model <name> --checkpoint <file> --release <folder>` | MedWeave | `backbone.onnx`, `backbone.json`, `contract.json` |
| `python -m serving.importers import-plugs --adapter <name> --site <id> --checkpoint <file> --backbone-checkpoint <file> --data <held-out> --release <folder>` | Each hospital, on its own files | Under `plugs/<site>/`: each Head and Tail as `.onnx` plus a `.json` card, and `parity.json`. Exits 1 if parity fails |
| `python -m serving.release assemble <folder> --criticality <class>` | MedWeave, with the cards and reports the hospitals sent | `release.json` |

Parity runs the torch chain too, so each hospital needs the Backbone checkpoint as well as
`backbone.onnx`. Neither is secret among members. For the P0 test checkpoint, all three commands run in
one place.

```text
<release>/release.json                                   ReleaseManifest (cards only)
<release>/backbone.onnx, backbone.json, contract.json    MedWeave and workers only
<release>/plugs/<site>/heads/<name>.onnx, <name>.json    the .onnx stays at that hospital
<release>/plugs/<site>/tails/<name>.onnx, <name>.json
<release>/plugs/<site>/parity.json
```

## Limits that stay (from the locked decisions)

| Limit | Why | What would lift it |
|---|---|---|
| One pass per input; fixed shapes per release (text is padded to a fixed length) | L4, L16 | A new design (cases G, H) |
| Cut tensors are float32 | L16 | Adding `FLOAT16` to the contract if measurements (07) show the network matters |
| The model must export to ONNX, and each part must fit in one file (protobuf caps a file at 2 GB) | L6 | Logged flip trigger: a Backbone that does not export, is larger than 2 GB, or runs materially slower on GPU moves to safetensors plus serving-owned code. Cards then gain a format field |
| Training checkpoints are torch | Today's only training format | Another format gets its own importer package next to this one |
| CPU only | No GPU worker yet | The CUDA option in `OnnxModel.load`, with TF32 off, when a GPU model is served |

## Evidence

**Probe, 2026-12-03:** the test checkpoint (`~/.medweave/fixtures/pathcnn-v1-group-seed0/`, 3 rounds,
83.1% test accuracy) exported at opset 23 for all three parts.

**Built importer, 2026-12-04:** that checkpoint became release `9de0908b64a4` through the three commands.
torch 2.15.0, onnxruntime 1.32.0, CPU.

| Site | Test images | Same top label | Largest difference (Head / Backbone / Tail) | Time |
|---|---|---|---|---|
| inst-1 | 7,180 | 100% | 5.1e-5 / 5.4e-5 / 1.1e-5 | 12 s |
| inst-2 | 7,180 | 100% | 4.8e-5 / 5.9e-5 / 1.6e-5 | — |
| inst-3 | 7,180 | 100% | 3.6e-5 / 6.4e-5 / 1.6e-5 | — |
| inst-4 | 7,180 | 100% | 3.8e-5 / 5.9e-5 / 1.2e-5 | — |

Sizes: `backbone.onnx` 376 KB, Head 16 KB, Tail 12 KB. No `.data` files were written.

## Dependencies (in `requirements.txt` with a reason line each)

| Package | Used by | Why |
|---|---|---|
| `onnxruntime==1.32.0` | artifacts | runs every part; 17–28 MB wheel, Python 3.14 builds |
| `onnx==1.23.2` | artifacts, importers | reads each file to refuse separate weight files; required by the exporter; ≥ 1.21.0 fixes the external-data path CVEs |
| `onnxscript==0.7.2` | importers | required by the dynamo exporter |

Requirements are split per role (client, gateway, worker) in 03, when there is something to install per
role. CI already runs `pytest tests` on Linux with `requirements.txt`, so no CI change is needed.

## Files

| Path | Change | Drift risk |
|---|---|---|
| `serving/artifacts/`: `onnx_model.py`, `parts.py`, `__init__.py` | new | med: loads untrusted files |
| `serving/importers/`: `adapter.py`, `export.py`, `parity.py`, `pipeline.py`, `__main__.py`, `__init__.py`, `adapters/__init__.py`, `adapters/path_cnn.py` | new | med: the only home of torch and training imports |
| `serving/release/`: `assemble.py`, `__main__.py`, `__init__.py` | new | low |
| `serving/contract/parity.py`; `serving/contract/__init__.py` | new `ParityReport`, `ParityCheck`, `PARITY_TOLERANCE`; exports `TensorSpecs` | low |
| `requirements.txt` | add the three packages | med |

No training file changes. The PathCNN adapter only calls the functions cited above.

## Tests (`tests/unit/serving/artifacts/`, `importers/`, `release/`)

CI has no trained checkpoint and no full dataset, so the tests use seeded, untrained models and the tiny
PathMNIST fixture (`tests/conftest.py`).

- **`OnnxModel`:**
  - runs a matching file;
  - refuses a SHA-256 mismatch before parsing;
  - refuses a file with separate weights, even when that file sits in the working directory;
  - refuses other input names or types, or another output shape;
  - one session runs on 8 threads at once.
- **The pipeline is not tied to PathCNN.** A small adapter defined only in the tests
  (`importers/conftest.py`) goes through export, parity and `assemble` unchanged. Its Head takes two
  inputs (`float32` and `int64`), and its Tail returns labelled classes and an unlabelled score. Its
  files then run as a chain from their cards.
- **PathCNN adapter:**
  - an untrained PathCNN becomes a passing release with single-file artifacts;
  - the served Head gives exactly training's result on the same images;
  - the Tail's probabilities sum to 1 within 1e-6;
  - refuses an unknown adapter name, a checkpoint without the expected keys, and a checkpoint for
    another split point.
- **`assemble`:**
  - rebuilds the fixture release exactly;
  - refuses 9 kinds of broken folder: another contract; a card for another Backbone; a card filed under
    another site; a site without a Tail; two Heads with one name; a missing, stale or failed parity
    report (values too far apart, or top labels that disagree).
- **Import rules:** only `serving/importers/` imports `torch`, `split_learning` or `institution_data`.
- **Mutations:** breaking each of 11 rules (SHA-256, separate weights, declared specs, preprocessing,
  label agreement, and six `assemble` rules) made a test fail.

## Done when

- [x] The test checkpoint becomes a release through the three commands.
- [x] Locally, the ONNX chain agrees with torch on the top label for all 7,180 test images at every site,
  within 1e-3.
- [x] The test-only adapter passes through the same pipeline.
- [ ] CI is green (runs on the first push).

# 02 — Artifacts and importers

**Status:** built on `feature/inference`; runtimes added 2026-12-05. All four formats pass on an NVIDIA L4
(synthetic data); the trained checkpoint has gone through the CPU formats only · Grounded at `970e971` ·
Security-sensitive: yes (loads model files) · Not gated · Depends on: 01.

## Goal

Turn a trained checkpoint of a MedWeave model into release files that serving runs, in the file format
chosen at import: ONNX, `torch.export` (PyTorch), TensorRT engine or Torch-TensorRT. One pipeline does this
for every model and every format. What is specific to one model lives in one **adapter** file; what is
specific to one format lives in one **runner** class and one **exporter**. PathCNN v1 is the first
adapter.

## What is shared and what each model or format supplies

| Shared by every model and format (pipeline) | Supplied by the model's adapter | Supplied by the format |
|---|---|---|
| SHA-256 check before any runtime reads a file | Build the Head, Backbone and Tail with training's code, then load the checkpoint's weights | A runner class: load a file, refuse other specs, `run` |
| Parity: the served files against PyTorch on every tensor | What a Head takes in and does first (e.g. a uint8 image, ÷255) | An exporter: torch module → file bytes |
| Cards, parity reports, `assemble` | What a Tail gives out and its labels, if any; held-out samples for parity | A file suffix |

Adding a model means one adapter file and one line in `ADAPTERS`. Adding a format means one runner class,
one exporter, one entry each in `RUNNERS`, `EXPORTERS`, `FileFormat` and `FILE_SUFFIXES`, and its library
in the import rules. The pipeline, workers, gateway, wire and client stay unchanged.

## Plugs are complete (rule for every adapter)

- A **Head** takes the input as the hospital's app has it: one or more named tensors of `float32`,
  `uint8` or `int64`. It returns the cut tensors.
- A **Tail** takes the Backbone's output and returns the final answer: one or more named tensors, each
  with optional labels.
- Everything in between (preprocessing, softmax, normalising) is part of the plug. Nothing else on the
  PC knows about it.
- **PathCNN v1:** the Head takes uint8 `image [1, 28, 28, 3]`, casts it to float, puts channels first,
  scales it the way the training pipeline that made the checkpoint did, then runs the Head: ÷255 for
  distributed training (`institution_data/batches.py:32-33`), ÷127.5 − 1 for the experiment runner
  (`experiments/pathmnist/data.py:83-84`). The cast comes first because TensorRT takes a uint8 input only straight into a cast. The Tail runs the Tail,
  then softmax, and returns `probabilities [1, 9]` labelled with the 9 PathMNIST classes. One Head
  (`tile`) and one Tail (`tissue-class`) per site.

## File formats

| Format (`FileFormat`) | Suffix | Runner | Runs on | Needs | Status |
|---|---|---|---|---|---|
| `onnx` | `.onnx` | `OnnxRunner` | CPU | onnxruntime, onnx | trained checkpoint and L4 test run |
| `torch-export` | `.pt2` | `TorchRunner` | CPU | torch (no model code) | trained checkpoint and L4 test run |
| `tensorrt` | `.engine` | `TensorRtRunner` | the NVIDIA GPU type that built it | tensorrt, cuda-python (no torch) | L4 test run (synthetic data) |
| `torch-tensorrt` | `.pt2` | `TorchTensorRtRunner` | NVIDIA GPU | torch, torch_tensorrt | L4 test run (synthetic data) |

Each part card names its own format, so a hospital's plugs and the Backbone may differ (tested: ONNX
plugs with a `torch.export` Backbone).

## `serving/artifacts/` (one runner class per format)

| File | Contents |
|---|---|
| `runner.py` | `Runner` (`inputs`, `outputs`, `run(arrays) -> dict[str, ndarray]`); `RUNNERS` (format → `"module:Class"`); `load_runner(file_format, data, sha256, inputs, outputs)`; `check_declared`; `ModelFileError` |
| `onnx_runner.py`, `torch_runner.py`, `tensorrt_runner.py`, `torch_tensorrt_runner.py` | One runner class each, with `load(data, inputs, outputs)` and `run` |
| `parts.py` | `load_backbone`, `load_head`, `load_tail`: each passes the card's format and the right specs to `load_runner`. Head = card inputs → contract inputs; Backbone = contract inputs → contract outputs; Tail = contract outputs → card outputs |

`load_runner`, for every format:

1. Checks the SHA-256 of `data` against the card before any runtime reads the bytes.
2. Imports only the runner module for that format. A machine therefore needs only the runtimes it serves:
   loading and running an ONNX part imports no torch or TensorRT (tested in a fresh process). A missing
   runtime is a plain `ModelFileError` ("needs 'tensorrt', which is not installed here").
3. The runner then refuses a file whose declared inputs and outputs differ from the specs.

Per runner:

- **ONNX:** refuses any tensor that points to a separate data file, because onnxruntime reads such a file
  from the working directory even when the model is given as bytes (measured 2026-12-04, onnxruntime
  1.32.0). Basic graph optimisation, no custom-op library. Names, number types and shapes must equal the
  specs. One session runs on several threads at once (tested with 8).
- **PyTorch (`torch.export`):** loads without the model's code. torch opens these files with pickle
  (`torch/export/pt2_archive/_package.py:893–980` in torch 2.15), so step 1 runs first, and only the
  party that made a file opens it (MedWeave's workers for the Backbone, the hospital's own PCs for its
  plugs). The file keeps inputs and outputs by position, so number types and shapes are compared in
  order and names come from the specs. The exported module itself refuses another batch size.
- **TensorRT engine:** TensorRT and cuda-python only. `deserialize_cuda_engine` returning nothing (another
  GPU type or TensorRT version) is refused; `engine_host_code_allowed` is set to False, so code embedded
  in an engine never runs. One execution context and one set of GPU buffers per runner, for the life of
  the process (one deployment serves one release); one request at a time. TensorRT keeps one logger per
  process, so the runner and the exporter share `LOGGER`.
- **Torch-TensorRT:** `TorchRunner` on the GPU, after importing `torch_tensorrt` to register its engine
  type.

All four run on one device fixed by the format today: CPU for ONNX and PyTorch, GPU for the TensorRT
formats. A device option for ONNX and PyTorch (CUDA, TF32 off) comes with the first GPU worker (03).

## `serving/importers/` (the only code that imports training packages)

| File | Job |
|---|---|
| `adapter.py` | The `Adapter` interface below, `TorchHead`, `TorchTail`, `ImporterError` |
| `exporters/__init__.py` | `EXPORTERS` (format → `"module:function"`), `export_part(file_format, module, inputs, outputs) -> bytes`; each exporter module is imported only when its format is used |
| `exporters/examples.py` | `example_inputs(specs, device)`: zeros of each spec's exact type and shape; no dim varies |
| `exporters/onnx_exporter.py` | `torch.onnx.export(dynamo=True, opset_version=23)`, names from the specs; bytes taken from the in-memory model, because saving to disk puts the weights in a separate `.onnx.data` file (measured) |
| `exporters/torch_exporter.py` | `torch.export.export` then `torch.export.save` to bytes |
| `exporters/tensorrt_exporter.py` | The ONNX export, parsed by TensorRT's `OnnxParser` and built with TF32 off. Run on the GPU type and TensorRT version that will serve the part. TensorRT takes a uint8 input only straight into a cast; otherwise the parser refuses the export with TensorRT's own message |
| `exporters/torch_tensorrt_exporter.py` | A GPU copy of the module, `torch_tensorrt.dynamo.compile` with FP32 only and TF32 off, saved as one `torch.export` file. The caller's module stays on the CPU as the parity reference |
| `parity.py` | `Stage(role, reference, served)`, `compare(stages, labelled_outputs, samples) -> ParityCheck`, `cut_samples` |
| `pipeline.py` | `import_backbone`, `import_plugs` and the files they write |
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
    def sample_labels(self, head_name: str, data: Path) -> np.ndarray: ...
```

- `TorchHead(name, module, inputs)` and `TorchTail(name, module, outputs, labels)` are complete plugs
  in torch form. Their fields become the Head and Tail cards.
- A module's `forward` takes its inputs in spec order and returns one tensor, or a tuple in output
  order.
- `name` is the adapter name training records for a run (`RunManifest.adapter`;
  `coordinator/session/driver.py:127` uses `path_cnn_v1-group`). This ties a release back to the run
  that trained it.
- `sample_labels` gives the true label of every sample, in the order `samples` yields them, so
  `import-plugs` can hold the served chain to training's recorded test accuracy.
- An adapter prepares inputs exactly as the training pipeline that made the checkpoint did. Two pipelines
  that prepare inputs differently need two adapters, even for the same network.
- Modules come back in evaluation mode with their weights loaded. Checkpoints are read with
  `weights_only=True`. Loading a checkpoint only reads it; nothing is trained.

**The PathCNN adapters** call training's own functions, so they cannot drift from what was trained.
There are two, because the two pipelines that train PathCNN scale images differently:

| Adapter | Training pipeline | Image scaling |
|---|---|---|
| `path_cnn_v1-group` | distributed training (the name `coordinator/session/driver.py:127` records) | ÷255 into [0, 1], the values of `institution_data.batches.to_model_inputs` |
| `path_cnn_v1-group-experiment` | the experiment runner, `experiments/pathmnist/run.py` | ÷127.5 − 1 into [−1, 1], through the runner's own `experiments.pathmnist.data.to_model_input` |


- **Structure:** `path_cnn_v1_config(norm="group")` (`split_learning/path_cnn.py:34`), the same value
  as training's `MODEL_CONFIG` (`coordinator/engine/turn.py:19`). It builds the parts with `build_head`,
  `build_backbone` and `build_tail` (`split_learning/head.py:30`, `backbone.py:36`, `tail.py:50`).
- **Weights:** loaded with `read_backbone_checkpoint` (`split_learning/checkpoint.py:82`), and with
  `read_checkpoint` (`:53`) for the `head` and `tail` entries, then `load_module_state` (`:32`).
- **Labels:** `CLASS_NAMES` (`institution_data/pathmnist.py:30`).
- **Samples and true labels:** the test split of a PathMNIST `.npz` file (`load_split`), the split both
  pipelines report their test accuracy on.

If training ever changes the split point under the same adapter name, loading the weights fails with a
shape error. It never fails silently (tested). Parity cannot catch a preprocessing mistake, because both
chains use the same wrapped Head. Two things catch it instead: tests that compare the tensor each Head
gives the network with its pipeline's own function, exactly; and the accuracy check below, which holds
the served chain to the test accuracy training recorded. Found on 2026-12-10: the test checkpoint came
from the experiment runner but was imported with the ÷255 adapter, so every part matched PyTorch while
the release scored 13–25% instead of 82–84%.

## Parity (split by who can run what)

A served file is checked against the PyTorch part it was exported from, on the machine that will run it.

| Check | Run by, where | Chains | Samples | Written to |
|---|---|---|---|---|
| Backbone | MedWeave, at `import-backbone`, on the machine that will serve it (for the TensorRT formats, the worker's GPU type) | PyTorch Backbone vs the Backbone file | 64 fixed random cut tensors (seed 0); MedWeave holds no hospital Head | `backbone-parity.json` (`BackboneParityReport`) |
| Plugs | Each hospital, at `import-plugs`, on its own files | PyTorch Head → PyTorch Backbone → PyTorch Tail vs Head file → PyTorch Backbone → Tail file, for every Head–Tail pair | The adapter's held-out samples for each Head | `plugs/<site>/parity.json` (`PlugParityReport`) |

- The Backbone card records the SHA-256 of the Backbone checkpoint. `import-plugs` refuses any other
  checkpoint before writing anything, so every hospital checks against the Backbone the release was made
  from.
- A hospital never needs to run the Backbone file, so a GPU-only Backbone does not block its check.
- Each chain feeds its own outputs forward, so a later stage's difference includes earlier drift; the
  `backbone/…` key of a plug check shows the Head's drift carried through the PyTorch Backbone.
- Differences are taken in float64, so integer outputs never wrap around.
- The full served chain (plug files and Backbone file together) is checked at publish (06) and
  acceptance (07).

The gate is the same for every model and format (`ParityCheck.passed`):

| Check | Pass |
|---|---|
| Every cut tensor and every Tail output | Largest absolute difference ≤ 1e-3 |
| Every labelled output | Same top label as PyTorch on 100% of samples |
| Unlabelled outputs (scores, embeddings) | Values only |

A Head–Tail pair also has to be as accurate as training measured (`PairCheck.passed`): `import-plugs`
takes `--training-accuracy`, the site's test accuracy from the training run's report, and the served chain's
share of correct top labels on the adapter's samples must be at most 0.01 below it (`ACCURACY_TOLERANCE`).
On the same test split the served chain should reproduce training's number to float noise; the tolerance
only absorbs that. An untrained model has no recorded accuracy and is held to 0 (the harness's sample
release).

## `serving/release/assemble.py`

`python -m serving.release assemble <release> --criticality <class>` builds `release.json` from the cards
and parity reports. It reads only JSON, so part files don't need to be in the folder. It refuses the
release unless:

- the Backbone card names the folder's contract;
- `backbone-parity.json` exists, names the Backbone card's file SHA-256, and passed;
- every Head and Tail card is in its own site's folder and has the Backbone card's file SHA-256 and
  contract id;
- every site has at least one Head and one Tail, and no two Heads or two Tails at a site share a name;
- every site has a passed parity report that matches its cards and covers each of its Head–Tail pairs.

`release_id` is then computed as in 01. Slice 06 adds `publish` and `withdraw` next to it.

## Commands and files

Plug files never leave their hospital. `--format` defaults to `onnx`.

| Command | Run by | Writes |
|---|---|---|
| `python -m serving.importers import-backbone --adapter <name> --format <format> --model <name> --checkpoint <file> --release <folder>` | MedWeave, on the machine that will serve the Backbone | `backbone.<suffix>`, `backbone.json`, `contract.json`, `backbone-parity.json`. Exits 1 if parity fails |
| `python -m serving.importers import-plugs --adapter <name> --format <format> --site <id> --checkpoint <file> --backbone-checkpoint <file> --data <held-out> --release <folder> --training-accuracy <share>` | Each hospital, on its own files | Under `plugs/<site>/`: each Head and Tail as `<name>.<suffix>` plus a `<name>.json` card, and `parity.json`. Exits 1 if parity or the accuracy check fails |
| `python -m serving.release assemble <folder> --criticality <class>` | MedWeave, with the cards and reports the hospitals sent | `release.json` |

Each hospital needs `contract.json`, `backbone.json` and the Backbone checkpoint; not the Backbone file.
None is secret among members. For the P0 test checkpoint, all three commands run in one place.

```text
<release>/release.json                                      ReleaseManifest (cards only)
<release>/backbone.<suffix>, backbone.json, contract.json   MedWeave and workers only
<release>/backbone-parity.json
<release>/plugs/<site>/heads/<name>.<suffix>, <name>.json   the part file stays at that hospital
<release>/plugs/<site>/tails/<name>.<suffix>, <name>.json
<release>/plugs/<site>/parity.json
```

## Limits that stay

| Limit | Why | What would lift it |
|---|---|---|
| One pass per input; fixed shapes per release (text is padded to a fixed length) | L4, L16 | A new design (cases G, H) |
| Cut tensors are float32 | L16 | Adding `FLOAT16` to the contract if measurements (07) show the network matters |
| A model must export in the chosen format; an ONNX file is capped at 2 GB (protobuf) | Each exporter's limits | Another format: `torch-export` has no 2 GB cap and needs no ONNX operator support |
| A TensorRT engine runs only on the GPU type and TensorRT version that built it | TensorRT | Import again on the new GPU type; the card's SHA-256 changes, so it is a new release |
| `torch.export` and Torch-TensorRT files are opened with pickle | torch 2.15 | Only the party that made a file opens it; its SHA-256 is checked first |
| The Backbone parity check uses random cut tensors, values only | MedWeave holds no hospital Head (L7) | The full chain is checked at publish (06) and acceptance (07) |
| ONNX and PyTorch run on CPU only | No GPU worker yet | The device option in 03 |
| TensorRT takes a uint8 input only straight into a cast | TensorRT 11 | Adapters cast uint8 inputs first (PathCNN does); a Head that does not is refused at export with TensorRT's message |
| The TensorRT formats have run only on synthetic data and untrained models | The trained checkpoint was not sent to Modal | Import the trained checkpoint on the worker's GPU type (03) |
| Training checkpoints are torch | Today's only training format | Another format gets its own importer package next to this one |

## Evidence

**Probe, 2026-12-03:** the test checkpoint (`~/.medweave/fixtures/pathcnn-v1-group-seed0/`, 3 rounds,
83.1% test accuracy) exported at opset 23 for all three parts.

**ONNX importer, 2026-12-04:** that checkpoint became release `9de0908b64a4` (full-chain plug check, the
design before 2026-12-05).

**Runtimes and split parity, 2026-12-05:** the same checkpoint through the three commands in both CPU
formats. torch 2.15.0, onnxruntime 1.32.0, macOS CPU.

| Format | Release | Backbone check (64 cut tensors) | Plug check per site (7,180 test images) | Same top label |
|---|---|---|---|---|
| `onnx` | `74b86bcac8d2` | 3.3e-6 | largest Head / Backbone / Tail difference: inst-1 5.1e-5 / 5.2e-5 / 1.1e-5; inst-2 4.8e-5 / 5.8e-5 / 1.6e-5; inst-3 3.6e-5 / 6.4e-5 / 1.7e-5; inst-4 3.8e-5 / 5.9e-5 / 1.2e-5 | 100% at every site |
| `torch-export` | `857253d61564` | 0 | 0 at every site and every tensor (the same kernels as PyTorch) | 100% at every site |

Both releases above were imported with the ÷255 adapter, but the test checkpoint came from the experiment
runner (÷127.5 − 1): they match PyTorch and are wrong, 13–25% accurate. They are superseded.

**Accuracy check, 2026-12-16:** the test checkpoint imported with `path_cnn_v1-group-experiment`, ONNX,
release `b6d5790d7a44`. Backbone check 3.3e-6. Every site's served accuracy on all 7,180 test images equals
the accuracy training recorded: inst-1 0.8171, inst-2 0.8444, inst-3 0.8350, inst-4 0.8291; largest plug
difference 9.7e-5, 100% same top label. With the ÷255 adapter the same site passes parity and fails the
accuracy check (tested where the checkpoint is present); with the experiment adapter switched back to ÷255,
three tests fail.

Sizes: ONNX Backbone 376 KB, Head 16 KB, Tail 12 KB; `torch.export` Backbone 412 KB, Head 28 KB, Tail
44 KB. No `.data` files were written. Import times are not reported: the machine was under heavy load
(load average about 46) during the run.

**All four formats on a GPU, 2026-12-05:** one-off Modal runs (ephemeral apps, nothing deployed) on an
NVIDIA L4 (compute 8.9, driver 620.70), Python 3.14.10, torch 2.15.0 with CUDA 13.2, TensorRT 11.4.0.106,
Torch-TensorRT 2.15.0, onnxruntime 1.32.0. Only code and synthetic data were sent: `serving/`,
`split_learning/`, `institution_data/`, `protos/` and the serving tests.

- `tests/unit/serving`: 98 passed, 2 skipped (the two "runtime not installed" tests, which cannot apply
  there). Every importer test runs once per format, so the test model and an untrained PathCNN pass
  import, both checks and `assemble` in all four formats.
- Untrained, seeded PathCNN on 256 synthetic images:

| Format | Backbone check | Plug check: Head / Backbone / Tail | Same top label | Backbone file |
|---|---|---|---|---|
| `onnx` | 2.9e-6 | 3.3e-6 / 4.1e-6 / 4.5e-8 | 100% | 382 KB |
| `torch-export` | 0 | 0 / 0 / 0 | 100% | 418 KB |
| `tensorrt` | 3.3e-6 | 3.6e-6 / 4.1e-6 / 6.0e-8 | 100% | 426 KB |
| `torch-tensorrt` | 3.3e-6 | 3.6e-6 / 4.1e-6 / 6.0e-8 | 100% | 607 KB |

- Found by the first GPU run: TensorRT 11 refused PathCNN's Head, which reordered the uint8 image before
  casting it. The Head now casts first (the same values; the test against training still passes).
- The code was written against TensorRT 10's documented interface and ran unchanged on TensorRT 11.4.

## Dependencies

| Package | Where | Why |
|---|---|---|
| `onnxruntime==1.32.0` (`requirements.txt`) | `onnx_runner.py` | runs ONNX parts; 17–28 MB wheel, Python 3.14 builds |
| `onnx==1.23.2` (`requirements.txt`) | `onnx_runner.py`, importers | reads each file to refuse separate weight files; required by the exporter; ≥ 1.21.0 fixes the external-data path CVEs |
| `onnxscript==0.7.2` (`requirements.txt`) | importers | required by the dynamo ONNX exporter |
| `torch` (already pinned for training) | `torch_runner.py`, importers | runs `torch.export` parts and is the parity reference |
| `tensorrt`, `cuda-python`, `torch-tensorrt` | GPU workers and the importer that builds TensorRT parts | not in `requirements.txt`: they do not install on macOS. Tested set (L4, 2026-12-05): `torch-tensorrt==2.15.0`, `tensorrt-cu13==11.4.0.106`, `cuda-python==13.5.0`, with torch 2.15.0 built for CUDA 13.2. Pinned in the GPU worker image (03) |

## Files

| Path | Change | Drift risk |
|---|---|---|
| `serving/contract/formats.py`; `cards.py` (`file_format`, `file_sha256`, `checkpoint_sha256`); `parity.py` (`ParityCheck`, `PairCheck`, `BackboneParityReport`, `PlugParityReport`); `__init__.py` | new or changed | med: every release id changes with the cards |
| `serving/artifacts/`: `runner.py`, `onnx_runner.py` (was `onnx_model.py`), `torch_runner.py`, `tensorrt_runner.py`, `torch_tensorrt_runner.py`, `parts.py`, `__init__.py` | new or changed | high: loads files |
| `serving/importers/`: `exporters/` (`__init__.py`, `examples.py`, `onnx_exporter.py` (was `export.py`), `torch_exporter.py`, `tensorrt_exporter.py`, `torch_tensorrt_exporter.py`), `parity.py`, `pipeline.py`, `__main__.py`, `__init__.py`; `adapter.py`, `adapters/` unchanged | new or changed | med: the only home of training imports |
| `serving/release/assemble.py` | Backbone parity report; new card fields | low |

No training file changes. The PathCNN adapter only calls the functions cited above.

## Tests (`tests/unit/serving/`)

CI has no trained checkpoint, no full dataset and no GPU, so the tests use seeded, untrained models and
the tiny PathMNIST fixture (`tests/conftest.py`).

- **`load_runner`:** a wrong SHA-256 is refused before any runtime reads the file, for all four formats;
  a format whose runtime is not installed is refused plainly; loading and running an ONNX part in a fresh
  process imports no torch or TensorRT.
- **ONNX runner:** runs a matching file; refuses non-ONNX bytes, separate weights (even from the working
  directory), and other input names or types or another output shape; one session on 8 threads.
- **PyTorch runner:** a `torch.export` file with uint8 and int64 inputs and two outputs runs exactly like
  its module, with output names from the specs; refuses another input order, input type, output shape or
  output count, bytes that are not a `torch.export` file, and a batch of 2.
- **Formats:** every format has a runner class and an exporter function that exist (checked without
  importing them); part file names carry their suffix.
- **`compare`:** a drifting stage shows in its own key and later ones; top-label disagreements are
  counted; integer outputs do not wrap around; an empty sample stream is refused.
- **The pipeline is not tied to PathCNN or ONNX.** A small adapter defined only in the tests
  (`importers/conftest.py`: a Head with `float32` and `int64` inputs, a Tail with labelled classes and an
  unlabelled score) goes through import, both checks and `assemble` in ONNX and `torch.export`, and its
  files run as a chain from their cards, in every format. ONNX plugs work with a `torch.export` Backbone. Another Backbone
  checkpoint is refused before anything is written. A Head, Backbone or Tail file that computes something
  else fails its own check, and `assemble` refuses the release.
- **Every format:** the importer tests take a `file_format` fixture, so each runs once per format; the
  TensorRT formats skip without an NVIDIA GPU and their libraries. On an L4 all of them pass.
- **PathCNN adapter:** in every format, an untrained PathCNN becomes a passing release; the
  served Head gives exactly training's result on the same images; the Tail's probabilities sum to 1;
  unknown adapters, checkpoints without the expected keys, and another split point are refused.
- **`assemble`:** rebuilds the fixture release exactly; refuses 12 kinds of broken folder, among them a
  missing, stale or failed Backbone parity report.
- **Import rules:** only `serving/importers/` imports training packages; each runtime library (onnx,
  onnxruntime, torch, tensorrt, cuda, torch_tensorrt) is imported only by its own runner or exporter.
- **Mutations:** breaking each of 15 rules made a test fail: the SHA-256 order, lazy runtime imports,
  separate ONNX weights, PyTorch declared inputs and outputs, the Backbone checkpoint binding, each of the
  three served files actually being checked, chains feeding themselves, integer differences, label
  agreement, and three Backbone-parity rules in `assemble`.

## Done when

- [x] The test checkpoint becomes a release through the three commands, in ONNX and `torch.export`.
- [x] Locally, the served files agree with PyTorch on the top label for all 7,180 test images at every
  site, within 1e-3, in both CPU formats.
- [x] The test-only adapter passes through the same pipeline in both CPU formats.
- [x] The TensorRT engine and Torch-TensorRT formats pass the same tests on a GPU (L4, 2026-12-05).
- [ ] The trained checkpoint in a TensorRT format, on the worker's GPU type (03).
- [ ] CI is green (runs on the first push).

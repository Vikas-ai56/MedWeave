# Proposal: SPEC amendment for inference

**Status:** Proposed — needs approval from all four members (SPEC §3.5). Nothing here is in effect:
`SPEC.md`, `global_rules.md` and `shared_interfaces.md` stay unchanged until every member approves.
**Date:** 2026-12-03 · **Design:** [00-overview.md](00-overview.md) · **Gates:** slices 03–07; slices
01 and 02 are types, a converter and tests, with no deployment.

## Why the spec has to change

SPEC FR-11 asks only for "a basic classification inference demonstration" as a later milestone
(`docs/SPEC.md:59`). Serving checkpoints to hospitals through a cloud service conflicts with:

| Where | Current text | Conflict |
|---|---|---|
| SPEC §1.7 (`:97-106`) | Excludes production hospital deployment and large-scale cloud deployment | A gateway on AWS and workers on a serverless GPU provider |
| SPEC FR-07 (`:55`), §2.7 (`:263-265`), §5.4 (`:671`) | Activations perturbed before transmission, mandatory | Inference sends clean cut tensors |
| SPEC §2.1 (`:119`) | Coordinator trusted; compute peers honest-but-curious | Two new parties see cut tensors: MedWeave's gateway and the GPU provider |
| SPEC §2.3 (`:192`) | One canonical Backbone checkpoint | Training keeps one; serving runs the latest release and, during a handover, the previous one |
| SPEC §2.6 (`:248-256`) | HTTP through the trusted relay | mTLS gRPC from hospital PCs to the gateway; HTTPS from the gateway to workers |
| `global_rules.md` §2 (`:30`) | No production infrastructure unless the specification requires it | This amendment is that requirement |
| `global_rules.md` §3 (`:38`) | Docstrings on important classes and functions | The inference lead's rule for `serving/`: one module docstring, no inline comments (R6) |
| `global_rules.md` §5 (`:59`) | Avoid new dependencies | pydantic, onnxruntime, onnx, onnxscript, httpx, boto3, modal are needed; tensorrt, cuda-python and torch-tensorrt on GPU workers that serve TensorRT parts (PI8) |
| DECISIONS 2026-11-13 (`:186`) | Mutual TLS rejected | Inference uses mTLS with per-device certificates |
| DECISIONS T3.4 (`:621-623`) | No revocation; one CA issues everything | A CA only for inference, and a deny-list for lost devices |

## Proposed decisions

Full entries are in [DECISIONS.md](../DECISIONS.md) under 2026-12-03, each marked **Proposed**.

| ID | Decision | Reason in one line |
|---|---|---|
| **PI1** | MedWeave serves only models trained through MedWeave, and only the serving cases A–E in the overview (one pass, fixed sizes, private Head, light plugs). | Serving an unchanged public model adds nothing, and its public first layers expose the input. |
| **PI2** | Split serving: Head and Tail on hospital PCs, the Backbone as a MedWeave service; one request = one input; 5 s budget; requests the service cannot answer in time wait in a queue on the PC. | Hospitals need no GPU or cloud account; input and prediction stay on the PC. |
| **PI3** | No activation noise at inference; noise stays a training setting. | Noise costs accuracy (σ 0.25: 3.5 points; 0.5: 5.7, `docs/features/data-and-privacy.md:114-117`) and cannot be fed to models not trained with it. |
| **PI4** | Trust: MedWeave's gateway is honest-but-curious; the GPU provider is a subprocessor under a BAA/DPA, required before real patient data; Heads are private and their files stay at their hospital; a CA only for inference, per-device certificates, a deny-list; no tensors stored or logged. | The Backbone must read the tensor to compute on it, so protection comes from who can call, who sees what, and what is kept. |
| **PI5** | Latest stable only. A release tool publishes and withdraws; the serving manifest lives outside training's control store; rollback is withdrawal. | Training decides what is stable; serving must keep working when training's control store is busy or down. |
| **PI6** | Scope for P0: slices 01–07. Probes, confidential compute, batching, several gateway instances and automatic plug distribution come after. | Nothing to measure yet beyond the first path. |
| **PI7** | Cloud: one gateway on AWS; workers as Modal Servers, one per release; regions chosen per hospital country (R1). | Always-on GPUs are not affordable; Modal Servers do not store request payloads. |
| **PI8** | New dependencies, each limited to where it runs: pydantic (all serving parts; already installed with FastAPI), onnxruntime (PCs and workers serving ONNX parts), onnx and onnxscript (importers), tensorrt, cuda-python and torch-tensorrt (GPU workers serving TensorRT parts, and the importer that builds them), httpx and boto3 (gateway), modal (operator only). torch, already a training dependency, also runs parts served in a PyTorch format. | Each machine installs only the runtimes its parts' formats need; a PC with ONNX plugs needs no torch. |
| **PI9** | `serving/` is owned by the inference lead. | Clear ownership (`global_rules.md` §4). |

## Proposed spec text

These edits go into the governing files in one commit that references this proposal.

**§1.7**, after the list:

> The inference track (§6, Inference) lifts the exclusion on cloud deployment for the inference service
> only: one gateway on AWS and Backbone workers on a serverless GPU provider. Real patient data requires
> a signed BAA/DPA with the provider. PACS/EMR integration and clinical claims remain excluded.

**FR-07, §2.7**, add: "Noise applies to training traffic only. Inference sends clean cut tensors
(PI3)."

**§2.1**, add: "The inference gateway is honest-but-curious and the GPU provider is a subprocessor:
both may see cut tensors; neither receives inputs, labels, Head or Tail weights, or predictions."

**§6**, a new track after Phase 3:

> ## Inference — serving trained checkpoints
>
> **Objective:** Serve the latest stable checkpoint of each model to the hospitals allowed to use it:
> Head and Tail on hospital PCs, the Backbone as a MedWeave service.
>
> **Acceptance:** the gates in `docs/inference/07-acceptance.md`.

**shared_interfaces**, a new section "Inference contract" pointing to `docs/inference/01-contracts-and-wire.md`.

**global_rules §2**, add: "The inference track requires one cloud service (the gateway on AWS) and one
serverless GPU provider." **§3**, add: "`serving/` follows one module docstring per file and no inline
comments."

## What all four members approve

| # | Item | M1 | M2 | M3 | M4 |
|---|---|---|---|---|---|
| 1 | PI1 what MedWeave serves | ☐ | ☐ | ☐ | ☐ |
| 2 | PI2 split serving, 5 s, PC queue | ☐ | ☐ | ☐ | ☐ |
| 3 | PI3 no noise at inference (privacy owner M3 signs first) | ☐ | ☐ | ☐ | ☐ |
| 4 | PI4 trust model | ☐ | ☐ | ☐ | ☐ |
| 5 | PI5 latest stable, publish and withdraw | ☐ | ☐ | ☐ | ☐ |
| 6 | PI6 scope | ☐ | ☐ | ☐ | ☐ |
| 7 | PI7 cloud and provider | ☐ | ☐ | ☐ | ☐ |
| 8 | PI8 dependencies | ☐ | ☐ | ☐ | ☐ |
| 9 | PI9 ownership, and the code-style rule for `serving/` (R6) | ☐ | ☐ | ☐ | ☐ |

## After approval

1. Apply the spec text above in one commit.
2. Mark these earlier documents, without deleting them, "Superseded for inference by
   `docs/inference/`": `docs/medweave-distributed-inference-plan.md`, `docs/medweave-distributed-design.md`
   §8, `docs/medweave-distributed-training-plan.md` (its inference lines), `docs/phase4-laptop-plan.md`
   (its inference items).
3. Change the 2026-12-03 inference entries in `docs/DECISIONS.md` from Proposed to Accepted.

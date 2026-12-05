# Inference

Specs for serving trained MedWeave checkpoints to hospitals. Slices 01 and 02 are built; to read the code, start
with [CODEBASE.md](CODEBASE.md). Specs, in reading order:

| Document | What it is |
|---|---|
| [00-overview.md](00-overview.md) | **Start here.** The design on one page: terms, boundaries, what "any model" means, decisions, slices |
| [proposal.md](proposal.md) | **Proposed** SPEC amendment and the approval checklist for all four members |
| [01-contracts-and-wire.md](01-contracts-and-wire.md) | Tensor, card, release and serving-manifest definitions; the wire messages |
| [02-artifacts-and-importer.md](02-artifacts-and-importer.md) | One runner per file format (ONNX, PyTorch, TensorRT, Torch-TensorRT); turning a training checkpoint into a release |
| [03-deployed-path.md](03-deployed-path.md) | Worker on Modal, gateway on AWS, first client, certificates |
| [04-gateway-protection.md](04-gateway-protection.md) | Deny-list, fair share, deadline admission, security suite |
| [05-client-queue.md](05-client-queue.md) | Requests that wait on the PC and complete later |
| [06-release-lifecycle.md](06-release-lifecycle.md) | Publish, handover, withdraw, expire |
| [07-acceptance.md](07-acceptance.md) | Gates A1–A7 and the demo |
| [PROGRESS.md](PROGRESS.md) | Status of every slice |
| [CODEBASE.md](CODEBASE.md) | Code map: review path, files, who writes what, terms, tests, what is verified |

The earlier inference specs (I0–I7, 1–3 December) are superseded in full and archived outside the
repository; nothing from them carries over except what the decision log records again on 2026-12-03.

## Working rules

- One branch and one pull request per slice, in the order of the overview's slice graph.
- Test first; the full suite green; `PROGRESS.md` updated in the same commit.
- Docs land in the same pull request as the code: `docs/CODEBASE.md`, `docs/features/inference.md`,
  `docs/DECISIONS.md`, `serving/README.md`, and `docs/shared_interfaces.md` once the proposal is approved.
- Conventional commits (`type(scope): summary`), no co-author trailers.
- New files carry one module docstring stating what the module owns and its contract; no inline
  comments; rationale goes to `docs/DECISIONS.md` (R6).
- No training file is changed by any slice. If a slice seems to need one, stop and raise it with the
  training team.
- Slices 03 and 04 cross the security boundary and get a second agent's fresh-context review before
  they are marked done.
- Nothing is provisioned on AWS or Modal without an explicit go-ahead, a budget alert and an entry in
  `serving/deploy/aws/TEARDOWN.md`. No real patient data reaches a provider before its BAA/DPA is signed.

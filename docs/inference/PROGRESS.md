# Inference progress

Status: `todo` · `doing` · `done` · `blocked`. Update the row (status, commit, evidence) in the same
commit as the work.

## Next up

1. **Spec review** — the inference lead reviews this suite.
2. **Proposal** — all four members review [proposal.md](proposal.md).
3. **01, 02** — built and committed on `feature/inference`; CI not yet run. Next: **03**, the deployed path (needs the AWS and Modal go-ahead).

## Slices

| Slice | What | Status | Gated by | Commit | Evidence |
|---|---|---|---|---|---|
| P | SPEC amendment proposal | doing: drafted | — | — | — |
| 01 | Contracts and wire | doing: built; CI not yet run | — | `feature/inference` | 2026-12-04: cut to plain definitions; plugs made model-agnostic (named, several inputs and outputs, optional labels); 31 tests pass (`tests/unit/serving`); removing each of five rules made a test fail; ruff clean |
| 02 | Artifacts and importers | doing: built; CI not yet run | — | `feature/inference` | 2026-12-05: four runtimes behind one runner interface, split parity. All four formats pass on an NVIDIA L4 (Modal one-off, synthetic data): 98 tests, untrained PathCNN within 6e-6 of PyTorch. Test checkpoint → releases `74b86bcac8d2` (ONNX) and `857253d61564` (`torch.export`), 4 sites × 7,180 images, 100% same top label, largest difference 6.4e-5 and 0; a test-only adapter unlike PathCNN passes in both CPU formats; 94 serving tests pass, 2 GPU tests skipped; breaking each of 15 rules made a test fail; ruff clean |
| 03 | Deployed path | todo | P 1–4, 7; AWS and Modal go-ahead | — | — |
| 04 | Gateway protection | todo | P 4 | — | — |
| 05 | Client queue | todo | P 2 | — | — |
| 06 | Release lifecycle | todo | P 5 | — | — |
| 07 | Acceptance A1–A7 | todo | P | — | — |

## Inputs in hand

- Test checkpoint: `~/.medweave/fixtures/pathcnn-v1-group-seed0/` (Backbone and four hospitals' Head/Tail,
  3 rounds, test accuracy 83.1%), trained from a frozen copy of `feature/distributed-training` at
  `970e971`. For development only.

## Blockers and open questions

- Open decisions R1–R7 in [00-overview.md](00-overview.md#open-decisions).
- AWS and Modal access are needed before slice 03 deploys.

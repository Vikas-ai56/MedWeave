# Inference progress

Status: `todo` · `doing` · `done` · `blocked`. Update the row (status, commit, evidence) in the same
commit as the work.

## Next up

1. **Spec review** — the inference lead reviews this suite.
2. **Proposal** — all four members review [proposal.md](proposal.md).
3. **01, 02** — built and committed on `feature/inference`; CI not yet run. Next: **03**, the deployed path (needs the AWS and Modal go-ahead).

## Direction change (2026-12-07)

The inference track must demonstrate the distributed-systems properties (fault tolerance, availability,
priority, load balancing, scalability), so serving moves from one AWS gateway to a **regional node** per
region (gateway, scheduler, Backbone workers), with Modal as an extra worker pool. Slices 01 and 02 carry
over unchanged. Slices 03–07 are being rewritten around this; until then the rows below describe the old
single-gateway plan. First build, on `feature/inference-node` (not committed): the Backbone worker
(`serving/worker`), the node (`serving/node`: identity from the device certificate, entitlement, size
checks, replaceable placement), the PC client with ordered failover (`serving/client`) and the inference
certificate authority (`serving/pki`). Scheduler added (`serving/node/scheduler.py`): urgent/routine/batch classes limited by the lowest of request, site
and model ceilings; urgent volume cap; batch reserve; fair share by site weight; slack ordering; early "busy" with
retry-after; bounded queue with displacement; node load in `Status`. Evidence: 166 serving tests pass (72 new, 41
over real sockets and certificates, 19 scheduler rules), stable over five runs; breaking each of twelve rules made a
test fail; ruff clean. Separate processes on loopback:
worker, two nodes and the client CLI answer; killing a node moves the client to the other (2 attempts); killing
the worker too gives "not answered". Release used: untrained PathCNN, parity passed; the trained test
checkpoint is not on this machine. Not built yet: request grouping, durable PC queue, Modal pool,
registry in the control log, deny-list, measurement harness.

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

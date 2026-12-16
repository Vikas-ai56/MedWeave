# Distributed training

Working area for the phase 4 distributed training track. Read in this order:

| Document | What it is |
|---|---|
| [PROGRESS.md](PROGRESS.md) | Status of every work item, gate checklist, what is next. Updated with every commit. |
| [WORKLOG.md](WORKLOG.md) | Dated, append-only record of each working session: commits, tests, measurements, surprises. |
| [../medweave-distributed-training-plan.md](../medweave-distributed-training-plan.md) | **Governing plan.** AWS topology, etcd coordination, training path, gates G0–G5, evidence. |
| [../medweave-distributed-design.md](../medweave-distributed-design.md) | Geo-distributed design and completion checklist the plan implements. |
| [../phase4-laptop-plan.md](../phase4-laptop-plan.md) | Earlier laptop-based plan. Source of code findings C1–C10 and the fault matrix. |
| [../inference/README.md](../inference/README.md) | Inference specs: serving trained checkpoints to hospitals. Training produces checkpoints; inference serves them. Supersedes the inference plan below for inference once approved. |
| [../medweave-distributed-inference-plan.md](../medweave-distributed-inference-plan.md) | Earlier companion serving plan; superseded in part by the inference proposal. |
| [../DECISIONS.md](../DECISIONS.md) | Decision log. Every distributed design choice gets an entry here. |
| [spec-phase4-proposal.md](spec-phase4-proposal.md) | **Proposed** SPEC amendment and approval checklist for all four members. |
| [baseline.md](baseline.md) | Pinned reference: revision, data hash, settings, test count, smoke-run result. |
| [aws-readiness.md](aws-readiness.md) | T5.5 readiness: P1–P6 status, the cross-host path, the regional evidence, and the request for the first billable stage. |

## Working rules

- Start new work from current `main`. The original training branch started at `32f061e`.
- See [project context](../PROJECT_CONTEXT.md) for the evidence index and reproduction commands.
- The Flower path stays runnable and is the baseline for every comparison.
- One work item at a time: test first, full suite green, then update PROGRESS and WORKLOG in the
  same commit as the change.
- Conventional commits (`type(scope): summary`), no co-author trailers.
- CI (`.github/workflows/ci.yml`) runs on PRs into `integration/demo` and `main` and on pushes to this
  branch: `Linux full suite` and `Windows coordinator`. It needs no cloud credentials.
- Nothing is provisioned on AWS without an explicit go-ahead; budget alerts and a teardown
  inventory come before the first apply.

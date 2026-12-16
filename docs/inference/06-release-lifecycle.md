# 06 — Release lifecycle

**Status:** SPEC, not built · Grounded at `970e971` · Security-sensitive: yes (decides what is served) ·
Gated by proposal item 5 · Depends on: 03.

> **Partly built in the regional-node build (2026-12-16, `feature/inference-mvp`).** The serving manifest is
> the release registry: each node follows its file (`serving/node/registry.py`) and takes a manifest only
> when its `version` is higher; an older, missing or unreadable file keeps the last good one. Publishing is
> writing a new file and renaming it over the old. Not built: the `publish` / `withdraw` / `status` tool,
> the smoke check through a deployed worker, and SSM as the source.

## Goal

Serve the latest stable release of each model, switch to a new one without breaking PCs that have not
switched yet, and roll back quickly. Training decides what is stable; this slice only publishes it.

## Decisions locked

L11, L12, L15 in [00-overview.md](00-overview.md); handover window R3; plug distribution R5.

## Operator tool (`python -m serving.release`)

| Command | What it does |
|---|---|
| `assemble` | From 02 (`python -m serving.release assemble`); `import-backbone` and `import-plugs` stay in `serving.importers`, because they need torch |
| `publish <release>` | Deploy the release's worker (03 provider glue); wait for `/healthz`; send the release's smoke inputs through the deployed worker and compare with their expected outputs (tolerance 1e-3); then write a new serving manifest version: this release becomes **latest**, the previous latest becomes **outgoing** until now + R3 |
| `withdraw <model>` | Remove the latest release now. The outgoing release, or else the most recently published one still deployable, becomes latest; its worker is redeployed first if it was stopped. With none left, the model is not served |
| `expire` | Drop outgoing releases past their window and stop their worker deployments |
| `status` | Serving manifest, worker deployments, and SSM version history |

- **Smoke inputs.** `import-backbone` stores 16 cut-tensor inputs and their expected Backbone outputs in
  the release folder, taken from the fixed random cut tensors of the Backbone parity check (02). They
  are used only by `publish`.
- **Manifest writes** go through `ServingManifest` (01): one pure function per transition
  (`publish`, `withdraw`, `expire`), then one SSM `PutParameter` with overwrite. The parameter's
  version history is the record of what was served when.
- **Timing.** The gateway polls every 30 s (03), so publish and withdraw take effect within 30 s.
  Requests already in flight finish on the release they named.

## Client behaviour (`serving/client/`)

- `Status` lists the releases the caller's site may use (latest, and outgoing during a handover).
- The client uses the latest release whose plugs are in its plug store; otherwise the outgoing one inside
  its window; otherwise it fails with "plugs for release X are not installed on this PC".
- A release is read once per request, so one prediction never mixes releases.
- **Getting plugs onto PCs (R5):** in P0 each hospital copies `release.json` and its `plugs/<site>/`
  folder for the new release into each PC's plug store (03) before or during the handover window.

## Per-file change map

| Path | Change | Drift risk | Why |
|---|---|---|---|
| `serving/release/` | add `transitions.py`, `publish.py`, `ssm.py`; commands next to `assemble` (02) | high | decides what is served |
| `serving/importers/__main__.py` | write smoke inputs at `import-backbone` | low | |
| `serving/client/predict.py`, `plugs.py` | release choice from `Status` and the plug store | med | |
| `serving/deploy/aws/TEARDOWN.md` | worker deployments per release | low | inventory |

## Tests

- Transitions (pure): publish makes the new release latest and the old one outgoing with the right
  window; withdraw promotes the outgoing release; with nothing left the model is unserved; expire removes
  only releases past their window; two models never affect each other.
- Gateway (loopback): a new manifest is picked up without a restart; an in-flight request finishes on
  its release; an outgoing release is answered inside its window and refused after.
- Client: switches to the new release once its plugs are present; falls back to the outgoing release
  when they are not; after a withdraw, switches back; a burst across a switch never mixes releases.
- `publish` refuses a release whose smoke check fails, and writes nothing to the manifest.
- `SsmSource` keeps the last good manifest when a read fails or returns something that does not parse.
- A second test checkpoint (seed 1) is trained the same way as the first, so switching is tested with two
  real releases.

## Docs in the same PR

- `docs/features/inference.md`: publishing, handover, withdrawing.
- `serving/deploy/README.md`: operator steps.
- `docs/DECISIONS.md`: mark the lifecycle decision implemented; the chosen R3.
- `docs/inference/PROGRESS.md` row 06.

## Done when

On the deployed path: publish release A, publish release B with PCs switching during a burst, withdraw
B back to A, and expire; every prediction carries exactly one release; the SSM history shows each step.

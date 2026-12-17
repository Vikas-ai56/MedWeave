import { recorded, type G3Accuracy, type G3Interval, type G3Owner, type G3Round } from "../records/recorded";
import type { Flow } from "../scene/globe/GlobeScene";
import { HOSPITALS, WITNESS } from "./sites";

/** The recorded AWS run g3-1216: one parity round, then five training rounds (v0 → v5). */
export type RunKey = "g3-parity" | "g3-train";

export interface Placement {
  owner: string;
  provider: string;
  ownerSeconds: number;
  providerSteps: number;
  cycleP50: number | null;
  cycleP95: number | null;
}

export interface RoundView {
  run: RunKey;
  round: number;
  summary: G3Round;
  placements: Placement[];
  intervals: G3Interval[];
  accuracy: G3Accuracy[];
  /** The Backbone version this round published (train rounds publish v1..v5; parity publishes v1). */
  version: number;
}

/** The coordinator of every g3 round: the deployment's leader candidate, Tokyo (inst-3). */
export const G3_COORDINATOR = "inst-3";

function placements(run: string, round: number): Placement[] {
  const owners = recorded.g3.owners.filter((o) => o.run === run && o.round === round);
  return owners.map((o: G3Owner) => {
    const provider = owners.find((p) => p.serves_as_provider_for === o.site)?.site ?? "";
    const cycle = recorded.g3.batch_cycles.find((c) => c.run === run && c.round === round && c.owner === o.site && c.provider === provider);
    return {
      owner: o.site,
      provider,
      ownerSeconds: o.owner_seconds,
      providerSteps: owners.find((p) => p.site === provider)?.provider_steps ?? 0,
      cycleP50: cycle?.p50_ms ?? null,
      cycleP95: cycle?.p95_ms ?? null,
    };
  });
}

export function roundView(run: RunKey, round: number): RoundView {
  const summary = recorded.g3.rounds.find((r) => r.run === run && r.round === round)!;
  return {
    run,
    round,
    summary,
    placements: placements(run, round),
    intervals: recorded.g3.intervals.filter((i) => i.run === run && i.round === round),
    accuracy: recorded.g3.accuracy.filter((a) => a.run === run && a.round === round),
    version: round,
  };
}

export const TRAIN_ROUNDS = recorded.g3.rounds.filter((r) => r.run === "g3-train").map((r) => r.round);

/** Flows of one recorded round: forward and backward on each owner → provider link, paced by its measured cycle. */
export function roundFlows(view: RoundView, phase: "train" | "publish" = "train"): Flow[] {
  const flows: Flow[] = [];
  for (const p of view.placements) {
    const period = p.cycleP50 ?? 300;
    flows.push({ from: p.owner, to: p.provider, kind: "forward", periodMs: period, idle: phase !== "train" });
    flows.push({ from: p.owner, to: p.provider, kind: "backward", periodMs: period, idle: phase !== "train" });
  }
  for (const s of [...HOSPITALS, WITNESS]) {
    if (s.id !== G3_COORDINATOR) flows.push({ from: G3_COORDINATOR, to: s.id, kind: "control", periodMs: 1000, idle: true });
  }
  for (const s of HOSPITALS) {
    if (s.id !== G3_COORDINATOR) flows.push({ from: G3_COORDINATOR, to: s.id, kind: "artifact", periodMs: 700, idle: phase !== "publish" });
  }
  return flows;
}

export function meanAccuracy(view: RoundView): number | null {
  if (!view.accuracy.length) return null;
  return view.accuracy.reduce((sum, a) => sum + a.test_accuracy, 0) / view.accuracy.length;
}

export function rtt(from: string, to: string): number | null {
  return recorded.g3.wan_icmp.find((w) => w.from === from && w.to === to)?.avg_ms ?? null;
}

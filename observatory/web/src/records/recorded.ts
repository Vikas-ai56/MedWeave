import type { EvidenceData } from "../api/types";
import raw from "./recorded.json";

/**
 * Typed view of recorded.json, written by `python -m observatory.evidence_bundle`.
 * Every dataset carries its own source so the page can say where a number came from.
 */
export interface Source {
  path: string;
  ref?: string;
  commit?: string;
  date: string;
  environment: string;
  [extra: string]: unknown;
}

export interface G3Round {
  run: "g3-parity" | "g3-train";
  round: number;
  overlap_lower_bound_s: number;
  overlap_point_s: number;
  overlap_proven: boolean;
  slowest_owner_s: number;
  fastest_owner_s: number;
  max_calibration_bound_ms: number;
  max_offset_drift_ms: number;
}

export interface G3Owner {
  run: string;
  round: number;
  site: string;
  region: string;
  owner_seconds: number;
  serves_as_provider_for: string;
  provider_steps: number;
}

export interface G3Interval {
  run: string;
  round: number;
  site: string;
  region: string;
  start_earliest: number;
  start_latest: number;
  finish_earliest: number;
  finish_latest: number;
  owner_seconds: number;
}

export interface G3Accuracy {
  run: string;
  site: string;
  region: string;
  round: number;
  version: number;
  test_accuracy: number;
  test_loss: number;
  test_samples: number;
}

export interface WanRow {
  from: string;
  to: string;
  samples: number;
  min_ms: number;
  avg_ms: number;
  max_ms: number;
  mdev_ms: number;
  loss_pct: number;
}

export interface CycleRow {
  run: string;
  round: number;
  owner: string;
  provider: string;
  batches: number;
  p50_ms: number;
  p95_ms: number;
  max_ms: number;
}

export interface Claim {
  claim_id: string;
  claim: string;
  experiment_id: string;
  raw: string;
  script: string;
  processed: string;
  figure: string;
  status: string;
}

export interface Percentiles {
  p50: number;
  p95: number;
  mean: number;
}

export interface Phase {
  n: number;
  ok: number;
  availability: number;
  forwarded_share: number;
  p50_ms: number;
  p95_ms: number;
  served_by_counts: Record<string, number>;
}

export interface FloodClass {
  [key: string]: unknown;
}

export interface T53Owner {
  site: string;
  letter: string;
  provider: string;
  start_ms: number;
  end_ms: number;
  steps_ms: number[];
  pid: number;
}

export interface T53 {
  owners: T53Owner[];
  overlap_ms: number;
  latest_start_ms: number;
  earliest_finish_ms: number;
  span_ms: number;
  clock_bound_us: number;
  budget: number;
  matches: Record<string, boolean>;
  processes: number;
  run: string;
  revision: string;
  date: string;
  data: string;
  kill: {
    leader_lapse_s: number;
    old_fence_epoch: number;
    versions: number[];
    matches: Record<string, boolean> | boolean;
    [k: string]: unknown;
  };
}

export interface Recorded {
  generated: string;
  ref: string;
  commit: string;
  g3: {
    rounds: G3Round[];
    owners: G3Owner[];
    intervals: G3Interval[];
    accuracy: G3Accuracy[];
    wan_icmp: WanRow[];
    etcd: { run: string; rounds: number; published_complete: number; keys: number; revision: number; largest_value_bytes: number }[];
    parity: {
      site: string;
      region: string;
      private_identical: boolean;
      backbone_identical: boolean;
      backbone_max_abs_difference: number;
      seconds_alone_in_process: number;
      seconds_across_regions: number;
      samples: number;
    }[];
    refusals: { run: string; attempt: string; expected: string; observed: string; refused: boolean }[];
    isolation: { run: string; site: string; files_opened: number; foreign_files_opened: number }[];
    batch_cycles: CycleRow[];
    source: Source & { cost_usd_estimate: number; cost_note: string };
  };
  c2_failover: {
    rows: {
      run: string;
      kind: string;
      stopped: string;
      leader_before: string;
      leader_during: string;
      leader_changed: boolean;
      new_leader_observed_s: number;
      write_committed_s: number;
      rejoined_converged_s: number;
      checks_passed: boolean;
      checks: number;
    }[];
    source: Source;
  };
  transport: {
    bytes: { path: string; bytes_per_batch: number; tensor_bytes_per_batch: number; payload_legs_per_batch: number; tls_connections_per_batch: number }[];
    latency: { path: string; call: string; p50_ms: number; p95_ms: number; samples: number; runs: number; setup_median_ms: number }[];
    source: Source;
  };
  local_overlap: { rows: { run: string; all_four_overlap_ms: number; source: string }[]; source: Source };
  noise: {
    rows: { noise_std: number; evaluation: string; round: number; owner: string; validation_accuracy: number; activation_change_pct: number; source: string }[];
    source: Source;
  };
  t21: {
    rows: { seed: number; macro_sequential: number; macro_averaging: number; difference_pp: number; worst_site_difference_pp: number }[];
    source: Source;
  };
  derived: { name: string; value: number | string; detail: string }[];
  claims: Claim[];
  inference: {
    source: Source & { report: string; release: string; model: string };
    correctness: { requested: number; passed: number; max_abs_error: number; label_agreement: number; cold_ms: number; warm: { p50_ms: number; p95_ms: number; p99_ms: number } };
    decomposition: {
      wire_bytes: Record<string, number>;
      stages_ms: Record<"head_ms" | "pack_ms" | "rpc_ms" | "unpack_ms" | "tail_ms" | "local_backbone_ms" | "total_ms", Percentiles>;
    };
    matrix: { from: string; to: string; tcp_p50_ms: number | null; cold_ms: number; warm_p50_ms: number | null; warm_p95_ms: number | null }[];
    scale_out: {
      nodes: number;
      clients: number;
      rps: number;
      errors: number;
      speedup: number;
      efficiency_pct: number;
      per_node: { region: string; rps: number; p50_ms: number; p95_ms: number; p99_ms: number | null }[];
    }[];
    scale_up: { slots: number; rps: number; p50_ms: number; p95_ms: number; errors: number }[];
    priority: Record<string, Record<string, FloodClass>>;
    availability: Record<string, { before: Phase; during: Phase; after: Phase; overall: number }>;
    stay_down: { before: Phase; during: Phase; after: Phase; overall_availability: number };
  };
  t53: T53;
  /** observatory/recorded.py: the headline numbers, property statuses and the negative result, as the backend serves them. */
  observatory: Omit<EvidenceData, "session">;
}

export const recorded = raw as unknown as Recorded;

export const AWS_SOURCE = recorded.g3.source;

export function claim(id: string): Claim | undefined {
  return recorded.claims.find((c) => c.claim_id === id);
}

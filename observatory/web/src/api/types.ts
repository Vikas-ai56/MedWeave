/** Contracts of observatory/app.py and observatory/lab.py, as the backend returns them. */

export type LabPhase = "off" | "starting" | "ready" | "busy" | "stopping" | "failed";

export interface Voter {
  name: string;
  letter: string;
  endpoint: string;
  up: boolean;
  pid?: number;
  member_id?: number;
  leader_id?: number;
  term?: number;
  revision?: number;
  raft_leader?: boolean;
}

export interface Coordinator {
  holder: string;
  letter: string;
  epoch: number;
  generation: string;
  lease_ttl: number;
  lease_granted: number;
  lease_id: number;
}

export interface RunView {
  head: number;
  versions: number[];
  window: { closure: string | null; frozen: string[]; floor: number; deadline_seconds: number } | null;
  cursors: Record<string, number>;
}

export interface ClusterView {
  voters: Voter[];
  raft_leader?: string | null;
  term?: number | null;
  up?: number;
  coordinator: Coordinator | null;
  run: RunView | null;
}

export interface LabHospital {
  site: string;
  letter: string;
  name: string;
  computes_for: string;
  trains_with: string;
  pid?: number;
  alive?: boolean;
  split_step?: string;
}

export interface LabEvent {
  seq: number;
  at: number;
  who: string;
  text: string;
  tone?: "good" | "bad" | "info" | string;
  screen?: string;
  record?: unknown;
}

export interface ReportLine {
  kind: string;
  [key: string]: unknown;
}

export interface Attempt {
  owner: string;
  provider: string;
  contribution: string;
  summary?: { num_samples?: number; [k: string]: unknown };
}

export interface PublishState {
  stage: "training" | "done" | "failed" | string;
  lines: ReportLine[];
  result: {
    outcome: unknown;
    committed: unknown;
    matches: Record<string, boolean>;
    copies: { digest: string; regions: string[] };
    timeline: { all_four_overlap_ms: number; latest_start_ms: number; earliest_finish_ms: number };
    [k: string]: unknown;
  } | null;
  root: string;
  budget: number;
  data: string;
}

export interface RecoverCheck {
  label: string;
  ok: boolean;
  detail: string;
}

export interface Fence {
  holder_id: string;
  generation: string;
  epoch: number;
  election_revision?: number;
}

export interface RecoverState {
  stage: "starting" | "training" | "waiting" | "armed" | "killing" | "waiting-for-lease" | "recovering" | "checking" | "done" | "failed" | string;
  lines?: ReportLine[];
  checks: RecoverCheck[] | null;
  deadline: number;
  window_opened_at?: number;
  frozen?: { frozen: string[]; [k: string]: unknown };
  lapse_s?: number;
  old_fence?: Fence;
  new_fence?: Fence;
  versions?: number[];
  outcome?: { version: number; included: string[]; excluded: string[]; closure: string };
}

export interface Environment {
  etcd_found: boolean;
  data: string;
  [k: string]: unknown;
}

export interface LabState {
  phase: LabPhase;
  operation: string | null;
  error: string | null;
  env: Environment;
  cluster: ClusterView;
  hospitals: LabHospital[];
  namespace: string | null;
  publish: PublishState | null;
  recover: RecoverState | null;
  events: LabEvent[];
  now: number;
}

export interface TensorRecord {
  shape: number[];
  dtype: string;
  bytes: number;
  sha256: string;
}

export interface BatchResult {
  batches: number;
  task: string;
  attempt: number;
  noise_std: number;
  images_sent: number;
  image_shape: number[];
  shapes_seen: number[][];
  data: string;
  wire: { operation: "forward" | "backward"; sequence: number; received: TensorRecord; sent: TensorRecord }[];
}

export interface FaultEvent {
  type: "message" | "compute";
  kind?: string;
  sequence?: number;
  direction?: "request" | "reply";
  action?: string;
  delivery?: number;
  note: string;
}

export interface FaultResult {
  fault: string;
  deliveries: number;
  training_steps: number;
  equal: boolean;
  failure: { sends: number; [k: string]: unknown } | null;
  sent_after_failure?: number;
  step?: { kind: string; sequence: number };
  target: FaultEvent[];
  fingerprints: Record<string, string>;
  reference: Record<string, string>;
  data: string;
}

export interface ServeClass {
  p50_ms: number;
  p95_ms: number;
  [k: string]: unknown;
}

export interface ServeSample {
  t: number;
  running: number;
  queued: Record<"urgent" | "routine" | "batch", number>;
}

export interface ServeResult {
  capacity: number;
  service_ms: number;
  classes: Record<"urgent" | "routine" | "batch", ServeClass>;
  samples: ServeSample[];
  capped: { served_as: string; [k: string]: unknown }[];
  peak_batch_queue: number;
  [k: string]: unknown;
}

export interface ServeInfo {
  available: boolean;
  hint?: string;
  commit?: string;
  last: ServeResult | null;
}

export interface ReplayData {
  owners: { site: string; letter: string; provider: string; start_ms: number; end_ms: number; steps_ms: number[] }[];
  overlap_ms: number;
  latest_start_ms: number;
  earliest_finish_ms: number;
  span_ms: number;
  clock_bound_us: number;
  budget: number;
  matches: Record<string, boolean>;
  processes: number;
  source: "recorded" | "live";
  run: string;
  revision: string | null;
  date?: string;
  data: string;
}

export interface EvidenceData {
  headlines: { value: string; label: string; revision: string; date: string; source: string }[];
  properties: { property: string; status: string; evidence: string; items: string }[];
  honest: { title: string; text: string; revision: string; source: string };
  session: {
    overlap_ms?: number;
    publish_matches?: boolean;
    recover_checks?: [number, number];
    lease_lapse_s?: number;
    faults?: Record<string, boolean>;
    urgent_p95_ms?: number;
  };
}

/* The dashboard's session snapshot (dashboard/backend/snapshot.py), mounted at /session. */

export type TurnStatus = "pending" | "active" | "completed" | "failed";

export interface Turn {
  round: number;
  owner: string;
  peer: string;
  status: TurnStatus;
  backbone_version: number;
  version_after: number | null;
  loss: number | null;
  accuracy: number | null;
  seconds: number | null;
  error: string | null;
  completed_at: string | null;
}

export interface CurrentTurn extends Turn {
  batches_done: number;
  batches_total: number;
  steps: { key: string; label: string; state: "done" | "active" | "pending" | "skipped" | "failed"; detail: string | null }[];
}

export interface SessionInstitution {
  id: string;
  name: string;
  status: "online" | "offline" | "training";
  role: "owner" | "peer" | "idle";
  last_seen_at: string;
  progress: { done: number; total: number } | null;
  contributions: number;
  computations: number;
  last_contribution: Turn | null;
}

export interface SessionSnapshot {
  session: {
    id: string;
    status: "pending" | "running" | "completed" | "failed";
    current_round: number;
    num_rounds: number;
    total_turns: number;
    completed_turns: number;
    current_owner: string | null;
    current_peer: string | null;
    created_at: string;
    completed_at: string | null;
  } | null;
  institutions: SessionInstitution[];
  current_turn: CurrentTurn | null;
  turns: Turn[];
  model: {
    backbone_version: number | null;
    latest_checkpoint_at: string | null;
    latest_checkpoint_by: string | null;
    completed_contributions: number;
    total_turns: number;
    session_status: string | null;
  } | null;
  noise: { mechanism: string; noise_scale: number } | null;
  events: { at: string; institution: string | null; type: string; message: string }[];
  database_exists: boolean;
}

export interface SessionSummary {
  id: string;
  status: string;
  created_at: string;
  [k: string]: unknown;
}

/** GET /api/cloud (observatory/cloud.py): the AWS deployment as the backend last read it over SSM. No ids or addresses. */
export interface CloudEtcd {
  answering: boolean;
  member?: string | null;
  leader?: string | null;
  raft_term?: number | null;
  raft_index?: number | null;
  version?: string | null;
  members?: number | null;
}

export interface CloudHost {
  site: string;
  name: string;
  region: string;
  role: string;
  ec2: string | null;
  reachable: boolean;
  units: Record<string, string>;
  etcd: CloudEtcd;
  error?: string | null;
}

export interface CloudNamespace {
  namespace: string;
  epoch: string | null;
  coordinator: string | null;
  runs: { run: string; latest_version: number | null }[];
}

export interface CloudSnapshot {
  enabled: boolean;
  at?: number;
  age_s?: number;
  error?: string;
  hourly_usd?: number | null;
  hosts?: CloudHost[];
  leader?: string | null;
  leaders_seen?: string[];
  record?: { namespaces: CloudNamespace[] };
}

/** POST /api/cloud/infer: one real prediction from the AWS deployment, relayed by the backend. */
export interface CloudPrediction {
  test_index: number;
  prediction: string;
  confidence: number;
  probabilities: { label: string; prob: number }[];
  entry_node?: string;
  served_by?: string;
  forwarded?: boolean;
  request_class?: string;
  release_id?: string;
  total_ms?: number;
  head_ms?: number;
  rpc_ms?: number;
  tail_ms?: number;
  wire_bytes_in?: number;
  wire_bytes_out?: number;
  roundtrip_ms: number;
}

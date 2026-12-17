import type { CurrentTurn, SessionInstitution, SessionSnapshot, Turn, TurnStatus } from "../api/types";

/**
 * A simulated session for demos without a coordinator, ported from dashboard/frontend/src/lib/simulate.js.
 * `simulateSnapshot(now, origin)` is a pure function of time returning the /api/dashboard shape, so the session
 * view renders it through the same code as real data. Accuracy and loss here are invented curves; the view
 * labels every simulated snapshot as a simulation.
 */
const INSTITUTIONS = [
  { id: "inst-1", name: "Hospital A" },
  { id: "inst-2", name: "Hospital B" },
  { id: "inst-3", name: "Hospital C" },
  { id: "inst-4", name: "Hospital D" },
];
const ROUNDS = 10;
const TOTAL_TURNS = ROUNDS * INSTITUTIONS.length;
const TURN_MS = 6400;
const COOLDOWN_MS = 16000;
const CYCLE_MS = TOTAL_TURNS * TURN_MS + COOLDOWN_MS;
const BATCHES = 351;
const START_TURN = 12;
const FAILED_TURN = 21;
const FAIL_AT = 0.46;
const NOISE = { mechanism: "gaussian", noise_scale: 0.25 };
const FIRST_ACTIVATION = 0.07;
const BATCHES_END = 0.82;
const COMPLETE = 0.94;

type StepKey = "selected" | "assigned" | "activations" | "noise" | "backbone" | "checkpoint" | "completed";
type StepState = CurrentTurn["steps"][number]["state"];

const STEP_LABELS: [StepKey, string][] = [
  ["selected", "Institution selected"],
  ["assigned", "Compute peer assigned"],
  ["activations", "Activations generated"],
  ["noise", "Noise applied"],
  ["backbone", "Backbone computation"],
  ["checkpoint", "Backbone checkpoint updated"],
  ["completed", "Contribution completed"],
];

interface Assignment {
  k: number;
  round_number: number;
  data_owner_id: string;
  compute_peer_id: string;
  status: TurnStatus;
  backbone_version: number;
  batches_done: number;
  batches_total: number;
  assigned_at: string;
  first_activation_at: string | null;
  completed_at: string | null;
  loss: number | null;
  accuracy: number | null;
  error: string | null;
}

const unit = (i: number, salt: number) => {
  const x = Math.sin(i * 12.9898 + salt * 78.233) * 43758.5453;
  return x - Math.floor(x);
};
const iso = (ms: number) => new Date(ms).toISOString();
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const accuracyAt = (k: number) => 0.885 - 0.43 * Math.exp(-k / 8) + (unit(k, 1) - 0.5) * 0.03;
const lossAt = (k: number) => 0.32 + 1.25 * Math.exp(-k / 7) + (unit(k, 2) - 0.5) * 0.05;
const inst = (i: number) => INSTITUTIONS[i % INSTITUTIONS.length]!;
const sessionId = (cycle: number) => `sim-${Math.floor(unit(cycle + 3, 9) * 0xffffffff).toString(16).padStart(8, "0")}`;

function assignment(k: number, phase: number, sessionStart: number): Assignment {
  const assignedAt = sessionStart + k * TURN_MS;
  const failed = k === FAILED_TURN && phase >= FAIL_AT;
  const completed = !failed && phase >= COMPLETE;
  const started = phase >= FIRST_ACTIVATION;
  const progress = clamp01((Math.min(phase, failed ? FAIL_AT : 1) - FIRST_ACTIVATION) / (BATCHES_END - FIRST_ACTIVATION));
  const endPhase = failed ? FAIL_AT : COMPLETE;
  return {
    k,
    round_number: Math.floor(k / INSTITUTIONS.length) + 1,
    data_owner_id: inst(k).id,
    compute_peer_id: inst(k + 1).id,
    status: failed ? "failed" : completed ? "completed" : "active",
    backbone_version: k > FAILED_TURN ? k - 1 : k,
    batches_done: Math.floor(progress * BATCHES),
    batches_total: BATCHES,
    assigned_at: iso(assignedAt),
    first_activation_at: started ? iso(assignedAt + FIRST_ACTIVATION * TURN_MS) : null,
    completed_at: failed || completed ? iso(assignedAt + endPhase * TURN_MS) : null,
    loss: completed ? lossAt(k) : null,
    accuracy: completed ? accuracyAt(k) : null,
    error: failed ? `Compute peer ${inst(k + 1).id} stopped responding during the Backbone computation` : null,
  };
}

function toTurn(a: Assignment): Turn {
  return {
    round: a.round_number,
    owner: a.data_owner_id,
    peer: a.compute_peer_id,
    status: a.status,
    backbone_version: a.backbone_version,
    version_after: a.status === "completed" ? a.backbone_version + 1 : null,
    loss: a.loss,
    accuracy: a.accuracy,
    seconds: a.completed_at ? (Date.parse(a.completed_at) - Date.parse(a.assigned_at)) / 1000 : null,
    error: a.error,
    completed_at: a.completed_at,
  };
}

function currentTurn(a: Assignment | undefined): CurrentTurn | null {
  if (!a) return null;
  const doneAll = a.status === "completed";
  const started = a.first_activation_at != null;
  const finishedBatches = a.batches_done >= a.batches_total;
  const states: Record<StepKey, StepState> = {
    selected: "done",
    assigned: "done",
    activations: started ? "done" : "active",
    noise: started ? "done" : "pending",
    backbone: finishedBatches || doneAll ? "done" : started ? "active" : "pending",
    checkpoint: doneAll ? "done" : finishedBatches ? "active" : "pending",
    completed: doneAll ? "done" : "pending",
  };
  if (a.status === "failed") {
    const firstOpen = STEP_LABELS.find(([key]) => states[key] === "active" || states[key] === "pending")?.[0];
    for (const [key] of STEP_LABELS) {
      if (states[key] === "active" || states[key] === "pending") states[key] = key === firstOpen ? "failed" : "pending";
    }
  }
  const details: Partial<Record<StepKey, string>> = { backbone: `${a.batches_done} / ${a.batches_total} batches` };
  return {
    ...toTurn(a),
    batches_done: a.batches_done,
    batches_total: a.batches_total,
    steps: STEP_LABELS.map(([key, label]) => ({ key, label, state: states[key], detail: details[key] ?? null })),
  };
}

function eventsFor(assignments: Assignment[], sessionStart: number, sessionDone: boolean, completedAt: string | null): SessionSnapshot["events"] {
  const events: SessionSnapshot["events"] = INSTITUTIONS.map((i, n) => ({
    at: iso(sessionStart - 4000 + n * 600),
    institution: i.id,
    type: "registration",
    message: `${i.name} registered as ${i.id}`,
  }));
  for (const a of assignments) {
    const owner = a.data_owner_id;
    events.push({ at: a.assigned_at, institution: owner, type: "assignment", message: `Round ${a.round_number}: ${owner} trains, ${a.compute_peer_id} computes the Backbone` });
    if (a.first_activation_at) events.push({ at: a.first_activation_at, institution: owner, type: "training", message: `${owner} sent its first noised activations` });
    if (a.status === "completed" && a.completed_at) {
      events.push({ at: a.completed_at, institution: a.compute_peer_id, type: "checkpoint", message: `Backbone v${a.backbone_version + 1} saved` });
      events.push({
        at: a.completed_at,
        institution: owner,
        type: "completion",
        message: `${owner} finished its turn: loss ${a.loss!.toFixed(3)}, accuracy ${Math.round(a.accuracy! * 100)}%`,
      });
    }
    if (a.status === "failed" && a.completed_at) events.push({ at: a.completed_at, institution: a.compute_peer_id, type: "failure", message: a.error ?? "failed" });
  }
  if (sessionDone && completedAt) {
    const done = assignments.filter((a) => a.status === "completed").length;
    events.push({ at: completedAt, institution: null, type: "completion", message: `Session finished: ${done} of ${TOTAL_TURNS} turns completed` });
  }
  return events.slice(-40).reverse();
}

function institutionsFor(assignments: Assignment[], running: boolean, current: Assignment | undefined, now: number): SessionInstitution[] {
  const failedNow = current?.status === "failed";
  return INSTITUTIONS.map((i, n) => {
    let role: SessionInstitution["role"] = "idle";
    if (running && current && i.id === current.data_owner_id) role = "owner";
    else if (running && current && i.id === current.compute_peer_id) role = "peer";
    const own = assignments.filter((a) => a.data_owner_id === i.id && a.status === "completed");
    const offline = failedNow && i.id === current?.compute_peer_id;
    const busy = running && current?.status === "active" && role !== "idle";
    const last = own[own.length - 1];
    return {
      id: i.id,
      name: i.name,
      status: offline ? "offline" : busy ? "training" : "online",
      role,
      last_seen_at: iso(offline && current?.completed_at ? Date.parse(current.completed_at) : now - (busy ? 400 : 1500 + unit(n, 5) * 4000)),
      progress: role === "owner" && current ? { done: current.batches_done, total: current.batches_total } : null,
      contributions: own.length,
      computations: assignments.filter((a) => a.compute_peer_id === i.id && a.status === "completed").length,
      last_contribution: last ? toTurn(last) : null,
    };
  });
}

export function simulateSnapshot(now: number, origin: number): SessionSnapshot {
  const elapsed = Math.max(0, now - origin) + START_TURN * TURN_MS;
  const cycle = Math.floor(elapsed / CYCLE_MS);
  const t = elapsed % CYCLE_MS;
  const sessionStart = origin - START_TURN * TURN_MS + cycle * CYCLE_MS;
  const turnIndex = Math.min(Math.floor(t / TURN_MS), TOTAL_TURNS);
  const phase = turnIndex < TOTAL_TURNS ? (t % TURN_MS) / TURN_MS : 1;
  const sessionDone = turnIndex >= TOTAL_TURNS;
  const assignments = Array.from({ length: Math.min(turnIndex + 1, TOTAL_TURNS) }, (_, k) => assignment(k, k < turnIndex ? 1 : phase, sessionStart));
  const current = assignments[assignments.length - 1];
  const completed = assignments.filter((a) => a.status === "completed");
  const lastCheckpoint = completed[completed.length - 1];
  const completedAt = sessionDone ? iso(sessionStart + TOTAL_TURNS * TURN_MS) : null;
  const running = !sessionDone;
  return {
    session: {
      id: sessionId(cycle),
      status: running ? "running" : "completed",
      current_round: current?.round_number ?? 0,
      num_rounds: ROUNDS,
      total_turns: TOTAL_TURNS,
      completed_turns: completed.length,
      current_owner: current?.data_owner_id ?? null,
      current_peer: current?.compute_peer_id ?? null,
      created_at: iso(sessionStart - 5000),
      completed_at: completedAt,
    },
    institutions: institutionsFor(assignments, running, current, now),
    current_turn: currentTurn(current),
    turns: assignments.map(toTurn),
    model: {
      backbone_version: completed.length,
      latest_checkpoint_at: lastCheckpoint?.completed_at ?? iso(sessionStart - 2000),
      latest_checkpoint_by: lastCheckpoint ? lastCheckpoint.compute_peer_id : "coordinator",
      completed_contributions: completed.length,
      total_turns: TOTAL_TURNS,
      session_status: running ? "running" : "completed",
    },
    noise: NOISE,
    events: eventsFor(assignments, sessionStart, sessionDone, completedAt),
    database_exists: true,
  };
}

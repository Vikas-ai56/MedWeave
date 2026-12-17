import type { ProvenanceKind } from "../components/ui";
import type { Area } from "../state/route";

export type DemoMode = "quick" | "full";

export interface DemoStep {
  id: string;
  area: Area;
  sub: string | null;
  /** Where what the step shows comes from; the dock labels it. */
  kind: ProvenanceKind;
  title: string;
  /** One plain sentence on screen while the step plays. */
  say: string;
  /** The second level: how it works, for whoever asks. */
  detail: string;
  /** Seconds at 1× speed for the view's own animation; see stepSeconds for how long the step lasts. */
  seconds: number;
  modes: DemoMode[];
}

const both: DemoMode[] = ["quick", "full"];
const full: DemoMode[] = ["full"];

/**
 * The guided demo is a recorded replay: every number on screen comes from the AWS run g3-1216, the inference
 * evaluation or a recorded local run. It starts no process and touches no cloud resource.
 */
export const STEPS: DemoStep[] = [
  {
    id: "map",
    area: "overview",
    sub: null,
    kind: "recorded-aws",
    title: "Four hospitals, one model",
    say: "Four hospitals in four AWS regions train one tissue classifier together. Their images never leave home.",
    detail: "Mumbai, Singapore, Tokyo and Sydney each hold a slice of PathMNIST. A fifth site in Seoul only votes in the control store.",
    seconds: 24,
    modes: both,
  },
  {
    id: "model",
    area: "training",
    sub: "model",
    kind: "explanation",
    title: "The model is cut in three",
    say: "Each hospital keeps the first and last layers. Only the middle, the Backbone, is shared.",
    detail: "Head 960 parameters, Backbone 92,736, Tail 1,161. The cut tensor is float32 [32,14,14]: 25,088 bytes per image.",
    seconds: 40,
    modes: full,
  },
  {
    id: "image",
    area: "training",
    sub: "image",
    kind: "explanation",
    title: "Follow one image",
    say: "The image stays in the hospital. Only feature maps cross to the provider, and only gradients come back.",
    detail: "Nine stages: load, Head forward, cut, Backbone forward on the provider, return, Tail and loss, backward, cut gradient, local updates.",
    seconds: 40,
    modes: both,
  },
  {
    id: "placement",
    area: "training",
    sub: "placement",
    kind: "recorded-aws",
    title: "Why this provider?",
    say: "Each hospital borrows another hospital's compute for the Backbone. The choice is recorded, and its cost is measured.",
    detail: "The recorded run used a fixed rotation. The batch cycle each pairing produced is plotted against the measured round-trip time.",
    seconds: 40,
    modes: full,
  },
  {
    id: "together",
    area: "training",
    sub: "together",
    kind: "recorded-aws",
    title: "Four trainings at once",
    say: "All four hospitals train in the same window. The overlap is measured with clock error bounds, not assumed.",
    detail: "Each bar spans the earliest to latest possible start and finish. The overlap is the lower bound that holds under every clock offset.",
    seconds: 28,
    modes: both,
  },
  {
    id: "publish",
    area: "training",
    sub: "publish",
    kind: "recorded-aws",
    title: "One version, published once",
    say: "After each round one Backbone version is committed to etcd and copied to three regions. Five rounds make v5.",
    detail: "The coordinator closes the round, stores the artifact, checks its digest in each region and advances the head only after that.",
    seconds: 28,
    modes: both,
  },
  {
    id: "boundary",
    area: "training",
    sub: "boundary",
    kind: "recorded-aws",
    title: "What crosses the boundary",
    say: "Feature maps are not images, but they are not anonymous either. Here is what was measured, and what was not.",
    detail: "Wrong-site requests were refused and no site opened another site's files. Noise is optional and is not differential privacy.",
    seconds: 40,
    modes: full,
  },
  {
    id: "quorum",
    area: "resilience",
    sub: "quorum",
    kind: "recorded-local",
    title: "Why three of five",
    say: "The control store keeps working while any three of its five voters agree. Seoul's witness breaks ties and trains nothing.",
    detail: "etcd uses Raft: a write commits once a majority stores it. Losing two voters is survivable, losing three stops writes.",
    seconds: 26,
    modes: both,
  },
  {
    id: "recover",
    area: "resilience",
    sub: "recover",
    kind: "recorded-local",
    title: "Kill the coordinator",
    say: "When the coordinator dies, its lease lapses, a new one takes over and the old one can no longer write.",
    detail: "The epoch fence rejects writes from a stale holder. A recorded local run shows the lapse, the new epoch and the version that followed.",
    seconds: 40,
    modes: full,
  },
  {
    id: "faults",
    area: "resilience",
    sub: "faults",
    kind: "explanation",
    title: "Broken messages",
    say: "Dropped, duplicated, delayed and reordered messages either change nothing or stop training cleanly.",
    detail: "Each scenario compares weight fingerprints with an undisturbed reference run.",
    seconds: 40,
    modes: full,
  },
  {
    id: "inference",
    area: "inference",
    sub: "measured",
    kind: "recorded-aws",
    title: "Serving a diagnosis",
    say: "The trained model answers requests across regions. Latency, throughput and failover were measured on AWS.",
    detail: "Head and Tail run where the image is; the Backbone call crosses the WAN. Numbers come from the recorded inference evaluation.",
    seconds: 26,
    modes: both,
  },
  {
    id: "scheduler",
    area: "inference",
    sub: "scheduler",
    kind: "recorded-aws",
    title: "Urgent cases first",
    say: "A priority queue lets urgent requests pass routine and batch work. This part is a scheduling demonstration.",
    detail: "Service time is simulated at 40 ms per request; the measured AWS priority results sit beside it.",
    seconds: 36,
    modes: full,
  },
  {
    id: "experiments",
    area: "experiments",
    sub: null,
    kind: "recorded-aws",
    title: "What the experiments say",
    say: "Accuracy, overlap, failover and noise results, each with a sentence on what it means.",
    detail: "Every chart exports its rows as CSV.",
    seconds: 40,
    modes: full,
  },
  {
    id: "evidence",
    area: "evidence",
    sub: "claims",
    kind: "recorded-aws",
    title: "Check every claim",
    say: "Each claim links to the raw file, the script and the processed table behind it. Open questions are marked as open.",
    detail: "The manifest lists 17 claims from the paper's evidence collection.",
    seconds: 20,
    modes: both,
  },
];

const READ_WORDS_PER_SECOND = 2.5;
const READ_PAUSE_SECONDS = 4;

export const stepsFor = (mode: DemoMode) => STEPS.filter((s) => s.modes.includes(mode));

/** The full walkthrough also shows each step's detail, so it holds the finished view long enough to read it. */
export function stepSeconds(step: DemoStep, mode: DemoMode): number {
  if (mode === "quick") return step.seconds;
  const words = step.detail.split(/\s+/).length;
  return step.seconds + Math.round(words / READ_WORDS_PER_SECOND) + READ_PAUSE_SECONDS;
}

export const totalSeconds = (mode: DemoMode) => stepsFor(mode).reduce((sum, s) => sum + stepSeconds(s, mode), 0);

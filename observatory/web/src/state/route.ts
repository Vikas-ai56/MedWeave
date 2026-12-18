import { useSyncExternalStore } from "react";

export type Area = "overview" | "training" | "inference" | "resilience" | "experiments" | "evidence";

export interface Route {
  area: Area;
  sub: string | null;
}

export const AREAS: { key: Area; label: string; subs: { key: string; label: string }[] }[] = [
  { key: "overview", label: "Overview", subs: [] },
  {
    key: "training",
    label: "Training",
    subs: [
      { key: "image", label: "Follow one image" },
      { key: "model", label: "Split model" },
      { key: "together", label: "Train together" },
      { key: "placement", label: "Placement" },
      { key: "publish", label: "Publish" },
      { key: "boundary", label: "Boundary" },
      { key: "session", label: "Session" },
    ],
  },
  {
    key: "inference",
    label: "Inference",
    subs: [
      { key: "request", label: "One request" },
      { key: "scheduler", label: "Priority queue" },
      { key: "measured", label: "Measured on AWS" },
    ],
  },
  {
    key: "resilience",
    label: "Resilience",
    subs: [
      { key: "cluster", label: "Cluster" },
      { key: "recover", label: "Recover" },
      { key: "faults", label: "Message faults" },
      { key: "quorum", label: "Why three of five" },
      { key: "aws", label: "AWS" },
    ],
  },
  { key: "experiments", label: "Experiments", subs: [] },
  {
    key: "evidence",
    label: "Evidence",
    subs: [
      { key: "properties", label: "Properties" },
      { key: "claims", label: "Claims" },
      { key: "session", label: "This session" },
    ],
  },
];

export function parseRoute(hash: string): Route {
  const [areaRaw, subRaw] = hash.replace(/^#\/?/, "").split("/");
  const area = AREAS.find((a) => a.key === areaRaw);
  if (!area) return { area: "overview", sub: null };
  const sub = area.subs.find((s) => s.key === subRaw)?.key ?? area.subs[0]?.key ?? null;
  return { area: area.key, sub };
}

export const href = (area: Area, sub?: string | null) => `#/${area}${sub ? `/${sub}` : ""}`;

export function navigate(area: Area, sub?: string | null): void {
  const next = href(area, sub);
  if (window.location.hash !== next) window.location.hash = next;
}

const subscribe = (listener: () => void) => {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
};

export function useRoute(): Route {
  const hash = useSyncExternalStore(subscribe, () => window.location.hash);
  return parseRoute(hash);
}

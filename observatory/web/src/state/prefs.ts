import { createStore, useStore } from "./store";

export type MotionPref = "full" | "reduced";
export type Theme = "night" | "paper";
export type Layer = "forward" | "backward" | "control" | "artifact" | "inference";

export interface Prefs {
  motion: MotionPref;
  theme: Theme;
  layers: Record<Layer, boolean>;
}

const systemReduced = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

function load(): Prefs {
  const base: Prefs = {
    motion: systemReduced ? "reduced" : "full",
    theme: "night",
    layers: { forward: true, backward: true, control: true, artifact: true, inference: false },
  };
  try {
    const saved = JSON.parse(localStorage.getItem("medweave.prefs") || "null") as Partial<Prefs> | null;
    return saved ? { ...base, ...saved, layers: { ...base.layers, ...saved.layers } } : base;
  } catch {
    return base;
  }
}

export const prefsStore = createStore<Prefs>(load());

prefsStore.subscribe(() => {
  const prefs = prefsStore.get();
  localStorage.setItem("medweave.prefs", JSON.stringify(prefs));
  apply(prefs);
});

export function apply(prefs: Prefs): void {
  document.documentElement.dataset.motion = prefs.motion;
  document.documentElement.dataset.theme = prefs.theme;
}

export const usePrefs = () => useStore(prefsStore, (p) => p);
export const useReducedMotion = () => useStore(prefsStore, (p) => p.motion === "reduced");

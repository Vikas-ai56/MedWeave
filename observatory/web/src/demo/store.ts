import { navigate } from "../state/route";
import { createStore, useStore } from "../state/store";
import { stepSeconds, stepsFor, type DemoMode, type DemoStep } from "./script";

export interface DemoState {
  active: boolean;
  mode: DemoMode;
  index: number;
  /** Seconds elapsed inside the current step, at demo speed. */
  elapsed: number;
  playing: boolean;
  speed: 1 | 1.5 | 2;
}

export const demoStore = createStore<DemoState>({ active: false, mode: "quick", index: 0, elapsed: 0, playing: false, speed: 1 });

const steps = () => stepsFor(demoStore.get().mode);
const go = (step: DemoStep | undefined) => step && navigate(step.area, step.sub);

let timer: ReturnType<typeof setInterval> | null = null;
let last = 0;

function tick(): void {
  const now = performance.now();
  const dt = (now - last) / 1000;
  last = now;
  const state = demoStore.get();
  if (!state.active || !state.playing) return;
  const step = steps()[state.index];
  if (!step) return;
  const elapsed = state.elapsed + dt * state.speed;
  const length = stepSeconds(step, state.mode);
  if (elapsed < length) {
    demoStore.set({ ...state, elapsed });
    return;
  }
  if (state.index + 1 >= steps().length) {
    demoStore.set({ ...state, elapsed: length, playing: false });
    return;
  }
  demoStore.set({ ...state, index: state.index + 1, elapsed: 0 });
  go(steps()[state.index + 1]);
}

function ensureTimer(): void {
  if (timer) return;
  last = performance.now();
  timer = setInterval(tick, 100);
}

export function startDemo(mode: DemoMode): void {
  demoStore.set({ active: true, mode, index: 0, elapsed: 0, playing: true, speed: demoStore.get().speed });
  go(steps()[0]);
  ensureTimer();
}

export function stopDemo(): void {
  demoStore.set((s) => ({ ...s, active: false, playing: false }));
  if (timer) clearInterval(timer);
  timer = null;
}

export function togglePlay(): void {
  last = performance.now();
  demoStore.set((s) => {
    const step = steps()[s.index];
    const finished = step && s.index === steps().length - 1 && s.elapsed >= stepSeconds(step, s.mode);
    return finished ? { ...s, index: 0, elapsed: 0, playing: true } : { ...s, playing: !s.playing };
  });
  if (demoStore.get().index === 0 && demoStore.get().elapsed === 0) go(steps()[0]);
}

export function jump(index: number): void {
  const target = Math.max(0, Math.min(steps().length - 1, index));
  demoStore.set((s) => ({ ...s, index: target, elapsed: 0 }));
  go(steps()[target]);
}

export const nextStep = () => jump(demoStore.get().index + 1);
export const prevStep = () => jump(demoStore.get().index - 1);
export const setSpeed = (speed: DemoState["speed"]) => demoStore.set((s) => ({ ...s, speed }));

/** Pause, without leaving, when the visitor navigates away from the step on screen. */
export function pauseIfOffRoute(area: string, sub: string | null): void {
  const state = demoStore.get();
  const step = steps()[state.index];
  if (!state.active || !step || !state.playing) return;
  if (step.area !== area || (step.sub && step.sub !== sub)) demoStore.set({ ...state, playing: false });
}

export const useDemo = () => useStore(demoStore, (s) => s);

/**
 * For views: the demo step for this id, if it is on screen, with progress 0..1.
 * Views map progress onto their own state (an image stage, a round) so the demo and the controls share one state.
 */
export function useDemoProgress(id: string): number | null {
  return useStore(demoStore, (s) => {
    if (!s.active) return null;
    const step = stepsFor(s.mode)[s.index];
    if (!step || step.id !== id) return null;
    return Math.round(Math.min(1, s.elapsed / step.seconds) * 100) / 100;
  });
}

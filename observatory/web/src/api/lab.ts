import { useCallback, useEffect, useState } from "react";

import { createStore, useStore } from "../state/store";
import { ApiError, getJson, postJson } from "./http";
import type { LabEvent, LabState } from "./types";

/**
 * The live local lab (observatory/lab.py). Polled every 500 ms while the page is visible, as the old page did.
 * `connection` is derived from what actually answered: nothing is shown as live unless /api/state replied.
 */
export type Connection = "connecting" | "online" | "offline";

interface LabStore {
  state: LabState | null;
  events: LabEvent[];
  connection: Connection;
  lastOk: number | null;
}

export const labStore = createStore<LabStore>({ state: null, events: [], connection: "connecting", lastOk: null });

let nextSeq = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
let failures = 0;

export async function refreshLab(): Promise<void> {
  try {
    const next = await getJson<LabState>(`/api/state?since=${nextSeq}`, 4000);
    const fresh = next.events;
    if (fresh.length) nextSeq = fresh[fresh.length - 1]!.seq + 1;
    failures = 0;
    labStore.set((old) => ({
      state: next,
      events: fresh.length ? [...old.events, ...fresh].slice(-300) : old.events,
      connection: "online",
      lastOk: Date.now(),
    }));
  } catch {
    failures += 1;
    labStore.set((old) => ({ ...old, connection: failures >= 2 || old.connection !== "online" ? "offline" : old.connection }));
  }
}

function loop(): void {
  const delay = labStore.get().connection === "offline" ? 4000 : 500;
  timer = setTimeout(async () => {
    if (document.visibilityState === "visible") await refreshLab();
    loop();
  }, delay);
}

export function startLabPolling(): () => void {
  void refreshLab();
  loop();
  const wake = () => document.visibilityState === "visible" && void refreshLab();
  document.addEventListener("visibilitychange", wake);
  return () => {
    if (timer) clearTimeout(timer);
    document.removeEventListener("visibilitychange", wake);
  };
}

export const useLabState = () => useStore(labStore, (s) => s.state);
export const useLabConnection = () => useStore(labStore, (s) => s.connection);
export const useLabEvents = () => useStore(labStore, (s) => s.events);

/** A POST with its own pending flag and error, refreshing the lab right after. */
export function useAction() {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = useCallback(async <T,>(path: string, body?: unknown): Promise<T | null> => {
    setPending(true);
    setError(null);
    try {
      const result = await postJson<T>(path, body, 600_000);
      await refreshLab();
      return result;
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : String(failure));
      return null;
    } finally {
      setPending(false);
    }
  }, []);
  return { run, pending, error, clearError: () => setError(null) };
}

/** GET once (and again on demand), with the error kept for display. */
export function useFetch<T>(path: string | null, timeoutMs = 120_000) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const load = useCallback(() => {
    if (!path) return;
    setLoading(true);
    setError(null);
    getJson<T>(path, timeoutMs)
      .then(setData, (failure: unknown) => setError(failure instanceof ApiError ? failure.message : String(failure)))
      .finally(() => setLoading(false));
  }, [path, timeoutMs]);
  useEffect(load, [load]);
  return { data, error, loading, reload: load, setData };
}

export const labLive = (state: LabState | null): boolean =>
  Boolean(state && (state.phase === "ready" || state.phase === "busy") && state.cluster.voters.length > 0);

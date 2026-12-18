import { createStore, useStore } from "../state/store";
import { getJson, postJson } from "./http";
import type { CloudPrediction, CloudSnapshot } from "./types";

/**
 * The AWS deployment, read by the backend over SSM (`python -m observatory --cloud`). The browser only sees the
 * backend's sanitized snapshot. The backend polls AWS every 15 s, so asking it more often would show nothing new.
 */
export type CloudStatus = "unknown" | "disabled" | "waiting" | "live" | "stale" | "error";

const STALE_AFTER_S = 60;

export const cloudStore = createStore<CloudSnapshot | null>(null);

export function cloudStatus(snap: CloudSnapshot | null): CloudStatus {
  if (!snap) return "unknown";
  if (!snap.enabled) return "disabled";
  if (snap.error) return "error";
  if (!snap.hosts) return "waiting";
  return (snap.age_s ?? 0) > STALE_AFTER_S ? "stale" : "live";
}

async function refresh(): Promise<void> {
  try {
    cloudStore.set(await getJson<CloudSnapshot>("/api/cloud", 4000));
  } catch {
    cloudStore.set(null);
  }
}

export function startCloudPolling(): () => void {
  let timer: ReturnType<typeof setTimeout>;
  const loop = async () => {
    if (document.visibilityState === "visible") await refresh();
    const enabled = cloudStore.get()?.enabled;
    timer = setTimeout(loop, enabled ? 5000 : 30_000);
  };
  void loop();
  return () => clearTimeout(timer);
}

export const useCloud = () => useStore(cloudStore, (s) => s);

export const cloudCanInfer = (snap: CloudSnapshot | null) => ["live", "stale"].includes(cloudStatus(snap));

export const predictOnCloud = (testIndex: number, requestClass: string) =>
  postJson<CloudPrediction>("/api/cloud/infer", { test_index: testIndex, request_class: requestClass }, 120_000);

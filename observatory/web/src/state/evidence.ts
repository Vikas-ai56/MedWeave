import type { ReactNode } from "react";

import type { ProvenanceKind } from "../components/ui";
import type { Source } from "../records/recorded";
import { createStore, useStore } from "./store";

/** What the evidence inspector shows: a claim, its source, and optional rows behind it. */
export interface EvidenceRequest {
  title: string;
  kind: ProvenanceKind;
  statement: ReactNode;
  source?: Partial<Source> & { path?: string };
  claims?: string[];
  rows?: Record<string, unknown>[];
  note?: ReactNode;
}

export const evidenceStore = createStore<EvidenceRequest | null>(null);
export const openEvidence = (request: EvidenceRequest) => evidenceStore.set(request);
export const closeEvidence = () => evidenceStore.set(null);
export const useEvidenceRequest = () => useStore(evidenceStore, (e) => e);

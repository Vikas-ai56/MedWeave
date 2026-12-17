import { useEffect, useState } from "react";

import type { Sample } from "../domain/classes";

export interface SampleIndex {
  split: string;
  dataset: string;
  images: Sample[];
}

let cache: Promise<SampleIndex> | null = null;

/** Nine PathMNIST test images, one per class, written by observatory.evidence_bundle into public/samples. */
export function useSamples(): SampleIndex | null {
  const [index, setIndex] = useState<SampleIndex | null>(null);
  useEffect(() => {
    cache ??= fetch(`${import.meta.env.BASE_URL}samples/index.json`).then((r) => r.json() as Promise<SampleIndex>);
    let alive = true;
    cache.then((value) => alive && setIndex(value)).catch(() => undefined);
    return () => {
      alive = false;
    };
  }, []);
  return index;
}

export const sampleUrl = (sample: Sample) => `${import.meta.env.BASE_URL}${sample.file}`;

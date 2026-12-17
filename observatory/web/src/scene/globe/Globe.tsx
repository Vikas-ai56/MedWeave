import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";

import { SITES } from "../../domain/sites";
import { usePrefs } from "../../state/prefs";
import { hover, select, selectionStore } from "../../state/selection";
import { FlatMap } from "./FlatMap";
import type { Flow, GlobeScene } from "./GlobeScene";

export interface GlobeHandle {
  flyToSite: (id: string) => void;
  resetView: () => void;
  setFocus: (id: string | null) => void;
}

interface Props {
  flows: Flow[];
  /** Captions under the city names, e.g. "owner · trains with Singapore". */
  captions?: Record<string, string>;
  dimmed?: string[];
  ariaLabel: string;
}

const LABEL_SIDE: Record<string, "left" | "right"> = { "inst-1": "left", "inst-2": "left", "inst-3": "right", "inst-4": "right", "witness-w": "left" };

export const Globe = forwardRef<GlobeHandle, Props>(function Globe({ flows, captions, dimmed = [], ariaLabel }, ref) {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<GlobeScene | null>(null);
  const labels = useRef(new Map<string, HTMLElement>());
  const prefs = usePrefs();
  const [mode, setMode] = useState<"loading" | "webgl" | "flat">("loading");
  const [ready, setReady] = useState(false);
  const [selected, setSelected] = useState<string | null>(selectionStore.get().selected);

  useEffect(() => selectionStore.subscribe(() => setSelected(selectionStore.get().selected)), []);

  useEffect(() => {
    let alive = true;
    let instance: GlobeScene | null = null;
    import("./GlobeScene").then(({ GlobeScene, webglAvailable }) => {
      if (!alive || !host.current) return;
      if (!webglAvailable()) {
        setMode("flat");
        return;
      }
      try {
        instance = new GlobeScene(host.current, {
          onHover: hover,
          onSelect: (id) => select(id),
          onReady: () => alive && setReady(true),
        });
      } catch {
        setMode("flat");
        return;
      }
      instance.attachLabels(labels.current);
      scene.current = instance;
      setMode("webgl");
    });
    return () => {
      alive = false;
      instance?.dispose();
      scene.current = null;
    };
  }, []);

  useEffect(() => scene.current?.setReducedMotion(prefs.motion === "reduced"), [prefs.motion, mode]);
  useEffect(() => {
    const visible = flows.filter((f) => prefs.layers[f.kind]);
    scene.current?.setFlows(visible);
  }, [flows, prefs.layers, mode]);
  useEffect(() => {
    scene.current?.setSelected(selected);
    if (selected) scene.current?.flyToSite(selected);
  }, [selected, mode]);
  useEffect(
    () =>
      selectionStore.subscribe(() => {
        scene.current?.setHovered(selectionStore.get().hovered);
      }),
    [],
  );

  useImperativeHandle(ref, () => ({
    flyToSite: (id) => scene.current?.flyToSite(id),
    resetView: () => scene.current?.resetView(),
    setFocus: (id) => scene.current?.setFocus(id),
  }));

  if (mode === "flat") return <FlatMap flows={flows.filter((f) => prefs.layers[f.kind])} captions={captions} ariaLabel={ariaLabel} />;

  return (
    <div ref={host} className={`globe${ready ? " ready" : ""}`} role="img" aria-label={ariaLabel}>
      {!ready && (
        <div className="globe-loading" aria-hidden>
          <span className="spinner" /> drawing the coastlines
        </div>
      )}
      <div className="globe-labels">
        {SITES.map((s) => (
          <button
            key={s.id}
            type="button"
            ref={(el) => {
              if (el) labels.current.set(s.id, el);
              else labels.current.delete(s.id);
            }}
            className={`globe-label ${LABEL_SIDE[s.id]} ${s.role}${dimmed.includes(s.id) ? " dim" : ""}`}
            style={{ ["--c" as string]: s.color }}
            onMouseEnter={() => hover(s.id)}
            onMouseLeave={() => hover(null)}
            onFocus={() => hover(s.id)}
            onBlur={() => hover(null)}
            onClick={() => select(selected === s.id ? null : s.id)}
            aria-pressed={selected === s.id}
          >
            <span className="city">
              {s.city}
              <span className="letter">{s.letter}</span>
            </span>
            <span className="cap">{captions?.[s.id] ?? (s.role === "witness" ? "witness · votes only" : s.label)}</span>
          </button>
        ))}
      </div>
    </div>
  );
});

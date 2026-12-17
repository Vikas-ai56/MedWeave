import { lazy, Suspense, useEffect, useState, type ComponentType } from "react";

import { EvidenceInspector } from "./components/EvidenceInspector";
import { ViewBoundary } from "./components/ViewBoundary";
import { pauseIfOffRoute, useDemo } from "./demo/store";
import { CommandPalette } from "./shell/CommandPalette";
import { DemoDock } from "./shell/DemoDock";
import { TopBar } from "./shell/TopBar";
import { useRoute, type Area } from "./state/route";

const VIEWS: Record<Area, ComponentType<{ sub: string | null }>> = {
  overview: lazy(() => import("./views/Overview")),
  training: lazy(() => import("./views/training/Training")),
  inference: lazy(() => import("./views/inference/Inference")),
  resilience: lazy(() => import("./views/resilience/Resilience")),
  experiments: lazy(() => import("./views/Experiments")),
  evidence: lazy(() => import("./views/evidence/Evidence")),
};

export function App() {
  const route = useRoute();
  const demo = useDemo();
  const [palette, setPalette] = useState(false);
  const View = VIEWS[route.area];

  useEffect(() => pauseIfOffRoute(route.area, route.sub), [route.area, route.sub]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPalette((p) => !p);
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  return (
    <div className={`app${demo.active ? " demo-on" : ""}`}>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <TopBar route={route} onPalette={() => setPalette(true)} />
      <main id="main" className={`main area-${route.area}`} tabIndex={-1}>
        <ViewBoundary key={route.area}>
          <Suspense
            fallback={
              <div className="view-loading">
                <span className="spinner" /> Loading
              </div>
            }
          >
            <View sub={route.sub} />
          </Suspense>
        </ViewBoundary>
      </main>
      <DemoDock />
      <EvidenceInspector />
      {palette && <CommandPalette onClose={() => setPalette(false)} />}
    </div>
  );
}

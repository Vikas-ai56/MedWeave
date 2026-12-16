import { useCallback, useEffect, useState } from "react";

import { SCREENS, TopBar } from "./components/Frame.jsx";
import Batch from "./screens/Batch.jsx";
import Cluster from "./screens/Cluster.jsx";
import Evidence from "./screens/Evidence.jsx";
import Faults from "./screens/Faults.jsx";
import Overview from "./screens/Overview.jsx";
import Publish from "./screens/Publish.jsx";
import Recover from "./screens/Recover.jsx";
import Serve from "./screens/Serve.jsx";
import Train from "./screens/Train.jsx";

const VIEWS = { cluster: Cluster, batch: Batch, train: Train, faults: Faults, publish: Publish, recover: Recover, serve: Serve, evidence: Evidence };

function fromHash() {
  const index = SCREENS.findIndex((screen) => `#/${screen.key}` === window.location.hash);
  return index;
}

export default function App() {
  const [index, setIndex] = useState(fromHash);
  const [mode, setMode] = useState(null);

  const go = useCallback((next) => {
    window.location.hash = next < 0 ? "" : `/${SCREENS[next].key}`;
    window.scrollTo({ top: 0 });
  }, []);

  useEffect(() => {
    const sync = () => setIndex(fromHash());
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);

  useEffect(() => {
    const keys = (event) => {
      if (event.target.closest("input, textarea, select") || event.metaKey || event.ctrlKey) return;
      if (event.key === "ArrowRight" && index < SCREENS.length - 1) go(index + 1);
      if (event.key === "ArrowLeft" && index >= 0) go(index - 1);
    };
    window.addEventListener("keydown", keys);
    return () => window.removeEventListener("keydown", keys);
  }, [index, go]);

  useEffect(() => setMode(index >= 0 ? SCREENS[index].mode : null), [index]);

  const View = index >= 0 ? VIEWS[SCREENS[index].key] : Overview;
  return (
    <>
      <TopBar index={index} go={go} mode={mode} />
      <View index={index} go={go} setMode={setMode} />
    </>
  );
}

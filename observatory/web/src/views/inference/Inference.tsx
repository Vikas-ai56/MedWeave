import { lazy, Suspense, type ComponentType } from "react";

import { SubNav } from "../../components/ui";
import { AREAS, navigate } from "../../state/route";

const SUBS: Record<string, ComponentType> = {
  request: lazy(() => import("./Request")),
  scheduler: lazy(() => import("./Scheduler")),
  measured: lazy(() => import("./Measured")),
};

export default function Inference({ sub }: { sub: string | null }) {
  const area = AREAS.find((a) => a.key === "inference")!;
  const View = SUBS[sub ?? "request"];
  return (
    <div className="area">
      <SubNav label="Inference" items={area.subs} value={sub} onChange={(key) => navigate("inference", key)} />
      <Suspense fallback={<div className="view-loading"><span className="spinner" /> Loading</div>}>{View && <View key={sub} />}</Suspense>
    </div>
  );
}

import { lazy, Suspense, type ComponentType } from "react";

import { SubNav } from "../../components/ui";
import { AREAS, navigate } from "../../state/route";

const SUBS: Record<string, ComponentType> = {
  cluster: lazy(() => import("./Cluster")),
  recover: lazy(() => import("./Recover")),
  faults: lazy(() => import("./Faults")),
  quorum: lazy(() => import("./Quorum")),
  aws: lazy(() => import("./Aws")),
};

export default function Resilience({ sub }: { sub: string | null }) {
  const area = AREAS.find((a) => a.key === "resilience")!;
  const View = SUBS[sub ?? "cluster"];
  return (
    <div className="area">
      <SubNav label="Resilience" items={area.subs} value={sub} onChange={(key) => navigate("resilience", key)} />
      <Suspense fallback={<div className="view-loading"><span className="spinner" /> Loading</div>}>{View && <View key={sub} />}</Suspense>
    </div>
  );
}

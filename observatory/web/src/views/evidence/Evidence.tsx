import { lazy, Suspense, type ComponentType } from "react";

import { SubNav } from "../../components/ui";
import { AREAS, navigate } from "../../state/route";

const SUBS: Record<string, ComponentType> = {
  properties: lazy(() => import("./Properties")),
  claims: lazy(() => import("./Claims")),
  session: lazy(() => import("./SessionEvidence")),
};

export default function Evidence({ sub }: { sub: string | null }) {
  const area = AREAS.find((a) => a.key === "evidence")!;
  const View = SUBS[sub ?? "properties"];
  return (
    <div className="area">
      <SubNav label="Evidence" items={area.subs} value={sub} onChange={(key) => navigate("evidence", key)} />
      <Suspense fallback={<div className="view-loading"><span className="spinner" /> Loading</div>}>{View && <View key={sub} />}</Suspense>
    </div>
  );
}

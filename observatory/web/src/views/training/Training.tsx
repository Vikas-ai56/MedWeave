import { lazy, Suspense, type ComponentType } from "react";

import { SubNav } from "../../components/ui";
import { AREAS, navigate } from "../../state/route";

const SUBS: Record<string, ComponentType> = {
  image: lazy(() => import("./FollowImage")),
  model: lazy(() => import("./ModelArch")),
  together: lazy(() => import("./Together")),
  publish: lazy(() => import("./Publish")),
  placement: lazy(() => import("./Placement")),
  boundary: lazy(() => import("./Boundary")),
  session: lazy(() => import("./Session")),
};

export default function Training({ sub }: { sub: string | null }) {
  const area = AREAS.find((a) => a.key === "training")!;
  const View = SUBS[sub ?? "image"];
  return (
    <div className="area">
      <SubNav label="Training" items={area.subs} value={sub} onChange={(key) => navigate("training", key)} />
      <Suspense fallback={<div className="view-loading"><span className="spinner" /> Loading</div>}>
        {View && <View key={sub} />}
      </Suspense>
    </div>
  );
}

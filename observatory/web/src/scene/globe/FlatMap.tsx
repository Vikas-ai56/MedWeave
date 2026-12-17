import { useEffect, useState } from "react";

import { SITES } from "../../domain/sites";
import { hover, select, useSelected } from "../../state/selection";
import type { Flow } from "./GlobeScene";

/** The 2D fallback when WebGL is unavailable: the same sites and links on an equirectangular map of Asia-Pacific. */
const VIEW = { lonMin: 55, lonMax: 170, latMin: -50, latMax: 55 };
const W = 1000;
const H = (W * (VIEW.latMax - VIEW.latMin)) / (VIEW.lonMax - VIEW.lonMin);
const x = (lon: number) => ((lon - VIEW.lonMin) / (VIEW.lonMax - VIEW.lonMin)) * W;
const y = (lat: number) => ((VIEW.latMax - lat) / (VIEW.latMax - VIEW.latMin)) * H;
const COLORS: Record<Flow["kind"], string> = {
  forward: "var(--forward)",
  backward: "var(--backward)",
  control: "var(--control)",
  artifact: "var(--artifact)",
  inference: "var(--text)",
};

export function FlatMap({ flows, captions, ariaLabel }: { flows: Flow[]; captions?: Record<string, string>; ariaLabel: string }) {
  const [paths, setPaths] = useState<string[]>([]);
  const selected = useSelected();

  useEffect(() => {
    void import("./geo").then(async ({ loadLand }) => {
      const land = await loadLand();
      const d = land.polygons
        .map((polygon) =>
          polygon
            .map((ring) => ring.map(([lon = 0, lat = 0], i) => `${i ? "L" : "M"}${x(lon).toFixed(1)},${y(lat).toFixed(1)}`).join("") + "Z")
            .join(""),
        )
        .filter((p) => p.length > 30);
      setPaths(d);
    });
  }, []);

  return (
    <div className="flatmap" role="img" aria-label={`${ariaLabel} (2D map)`}>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet">
        <g className="land">{paths.map((d, i) => <path key={i} d={d} />)}</g>
        {flows.map((f) => {
          const a = SITES.find((s) => s.id === f.from);
          const b = SITES.find((s) => s.id === f.to);
          if (!a || !b) return null;
          const mx = (x(a.lon) + x(b.lon)) / 2;
          const my = (y(a.lat) + y(b.lat)) / 2 - (f.kind === "backward" ? 70 : 50);
          return (
            <path
              key={`${f.kind}${f.from}${f.to}`}
              d={`M${x(a.lon)},${y(a.lat)} Q${mx},${my} ${x(b.lon)},${y(b.lat)}`}
              fill="none"
              stroke={COLORS[f.kind]}
              strokeWidth={1.4}
              strokeDasharray={f.kind === "control" ? "4 5" : undefined}
              opacity={f.idle ? 0.3 : 0.8}
              markerEnd="url(#arrow)"
            />
          );
        })}
        <defs>
          <marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L8,4 L0,8 z" fill="var(--muted)" />
          </marker>
        </defs>
        {SITES.map((s) => (
          <g
            key={s.id}
            transform={`translate(${x(s.lon)},${y(s.lat)})`}
            className="flat-site"
            tabIndex={0}
            role="button"
            aria-label={`${s.city}, ${s.label}`}
            onMouseEnter={() => hover(s.id)}
            onMouseLeave={() => hover(null)}
            onClick={() => select(selected === s.id ? null : s.id)}
            onKeyDown={(e) => e.key === "Enter" && select(s.id)}
          >
            {s.role === "witness" ? <rect x={-6} y={-6} width={12} height={12} transform="rotate(45)" fill="none" stroke={s.color} strokeWidth={2} /> : <circle r={7} fill={s.color} />}
            {selected === s.id && <circle r={14} fill="none" stroke={s.color} />}
            <text x={12} y={4} className="city">{s.city}</text>
            <text x={12} y={20} className="cap">{captions?.[s.id] ?? s.label}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

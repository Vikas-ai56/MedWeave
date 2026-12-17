import { useState } from "react";

import { ticks, useWidth } from "./useWidth";

export interface Series {
  key: string;
  label: string;
  color: string;
  points: { x: number; y: number }[];
  dashed?: boolean;
}

interface Props {
  series: Series[];
  xLabel: string;
  yLabel: string;
  yFormat?: (v: number) => string;
  xFormat?: (v: number) => string;
  yDomain?: [number, number];
  xTicks?: number[];
  height?: number;
  reference?: { y: number; label: string } | null;
  ariaLabel: string;
}

const PAD = { top: 16, right: 132, bottom: 40, left: 56 };

/** Lines with end labels, a crosshair and a tooltip listing every series at the nearest x. */
export function LineChart({ series, xLabel, yLabel, yFormat = (v) => String(v), xFormat = (v) => String(v), yDomain, xTicks, height = 280, reference, ariaLabel }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const ys = series.flatMap((s) => s.points.map((p) => p.y));
  const [y0, y1] = yDomain ?? [Math.min(...ys), Math.max(...ys)];
  const x0 = xs[0] ?? 0;
  const x1 = xs[xs.length - 1] ?? 1;
  const plotW = width - PAD.left - PAD.right;
  const plotH = height - PAD.top - PAD.bottom;
  const sx = (v: number) => PAD.left + ((v - x0) / (x1 - x0 || 1)) * plotW;
  const sy = (v: number) => PAD.top + (1 - (v - y0) / (y1 - y0 || 1)) * plotH;
  const nearest = (px: number) => xs.reduce((best, v) => (Math.abs(sx(v) - px) < Math.abs(sx(best) - px) ? v : best), xs[0] ?? 0);

  const ends = series
    .map((s) => ({ s, last: s.points[s.points.length - 1] }))
    .filter((e) => e.last)
    .map((e) => ({ ...e, y: sy(e.last!.y) }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i]!.y = Math.max(ends[i]!.y, ends[i - 1]!.y + 15);

  return (
    <div className="chart" ref={ref}>
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={ariaLabel}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setHoverX(nearest(e.clientX - box.left));
        }}
        onMouseLeave={() => setHoverX(null)}
      >
        {ticks(y0, y1, 4).map((t) => (
          <g key={t}>
            <line x1={PAD.left} x2={PAD.left + plotW} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={PAD.left - 8} y={sy(t) + 4} textAnchor="end" className="tick">
              {yFormat(t)}
            </text>
          </g>
        ))}
        {(xTicks ?? xs).map((t) => (
          <text key={t} x={sx(t)} y={height - PAD.bottom + 18} textAnchor="middle" className="tick">
            {xFormat(t)}
          </text>
        ))}
        <text x={PAD.left} y={height - 4} className="axis-label">
          {xLabel}
        </text>
        <text x={PAD.left} y={PAD.top - 4} className="axis-label">
          {yLabel}
        </text>
        {reference && (
          <g>
            <line x1={PAD.left} x2={PAD.left + plotW} y1={sy(reference.y)} y2={sy(reference.y)} className="reference" />
            <text x={PAD.left + plotW - 4} y={sy(reference.y) - 6} textAnchor="end" className="tick">
              {reference.label}
            </text>
          </g>
        )}
        {series.map((s) => (
          <g key={s.key}>
            <polyline
              points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
              strokeDasharray={s.dashed ? "5 4" : undefined}
            />
            {s.points.length < 12 &&
              s.points.map((p) => <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--bg-2)" strokeWidth={2} />)}
          </g>
        ))}
        {ends.map(({ s, y }) => (
          <text key={s.key} x={PAD.left + plotW + 10} y={y + 4} className="end-label">
            <tspan fill={s.color}>●</tspan> {s.label}
          </text>
        ))}
        {hoverX != null && <line x1={sx(hoverX)} x2={sx(hoverX)} y1={PAD.top} y2={PAD.top + plotH} className="crosshair" />}
      </svg>
      {hoverX != null && (
        <div className="chart-tip" style={{ left: Math.min(sx(hoverX) + 12, width - 220) }}>
          <b>
            {xLabel} {xFormat(hoverX)}
          </b>
          {series.map((s) => {
            const p = s.points.find((q) => q.x === hoverX);
            return p ? (
              <div key={s.key} className="spread">
                <span>
                  <i className="swatch" style={{ background: s.color }} /> {s.label}
                </span>
                <span className="mono">{yFormat(p.y)}</span>
              </div>
            ) : null;
          })}
        </div>
      )}
    </div>
  );
}

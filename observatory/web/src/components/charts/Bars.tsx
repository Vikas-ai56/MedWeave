import { useState, type ReactNode } from "react";

import { ticks, useWidth } from "./useWidth";

export interface Bar {
  key: string;
  label: ReactNode;
  value: number;
  color?: string;
  /** Optional range drawn as a thin whisker, e.g. p50 to p95. */
  whisker?: [number, number];
  tooltip?: ReactNode;
}

interface Props {
  bars: Bar[];
  format: (v: number) => string;
  max?: number;
  ariaLabel: string;
  labelWidth?: number;
  reference?: { value: number; label: string } | null;
}

const ROW = 30;

/** Horizontal bars with the value at the tip; whiskers for a spread. */
export function Bars({ bars, format, max, ariaLabel, labelWidth = 150, reference }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<string | null>(null);
  const top = max ?? Math.max(...bars.map((b) => Math.max(b.value, b.whisker?.[1] ?? 0)), reference?.value ?? 0) * 1.08;
  const plot = width - labelWidth - 72;
  const x = (v: number) => labelWidth + (v / (top || 1)) * plot;
  const height = bars.length * ROW + 30;
  const active = bars.find((b) => b.key === hover);
  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel}>
        {ticks(0, top, 4).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={0} y2={bars.length * ROW} className="grid" />
            <text x={x(t)} y={bars.length * ROW + 18} textAnchor="middle" className="tick">
              {format(t)}
            </text>
          </g>
        ))}
        {bars.map((b, i) => {
          const y = i * ROW + 8;
          const w = Math.max(2, x(b.value) - labelWidth);
          return (
            <g key={b.key} onMouseEnter={() => setHover(b.key)} onMouseLeave={() => setHover(null)} opacity={hover && hover !== b.key ? 0.5 : 1}>
              <rect x={0} y={y - 6} width={width} height={ROW} fill="transparent" />
              <text x={labelWidth - 10} y={y + 11} textAnchor="end" className="lane-label">
                {b.label}
              </text>
              <path d={`M${labelWidth},${y} h${w - 4} a4,4 0 0 1 4,4 v6 a4,4 0 0 1 -4,4 h${-(w - 4)} z`} fill={b.color ?? "var(--blue)"} />
              {b.whisker && (
                <line x1={x(b.whisker[0])} x2={x(b.whisker[1])} y1={y + 7} y2={y + 7} stroke="var(--text-2)" strokeWidth={1.5} />
              )}
              <text x={x(Math.max(b.value, b.whisker?.[1] ?? 0)) + 8} y={y + 11} className="value">
                {format(b.value)}
              </text>
            </g>
          );
        })}
        {reference && (
          <g>
            <line x1={x(reference.value)} x2={x(reference.value)} y1={0} y2={bars.length * ROW} className="reference" />
            <text x={x(reference.value) + 4} y={10} className="tick">
              {reference.label}
            </text>
          </g>
        )}
      </svg>
      {active?.tooltip && <div className="chart-tip">{active.tooltip}</div>}
    </div>
  );
}

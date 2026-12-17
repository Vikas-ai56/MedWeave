import { useState, type ReactNode } from "react";

import { ticks, useWidth } from "./useWidth";

export interface GanttRow {
  key: string;
  label: ReactNode;
  color: string;
  /** Earliest and latest possible start and finish, in the chart's unit. Equal values mean no uncertainty. */
  startEarliest: number;
  startLatest: number;
  finishEarliest: number;
  finishLatest: number;
  marks?: number[];
  tooltip: ReactNode;
}

interface Props {
  rows: GanttRow[];
  max: number;
  unit: string;
  overlap?: { from: number; to: number; label: string } | null;
  playhead?: number | null;
  ariaLabel: string;
}

const LANE = 34;
const BAR = 14;
const LEFT = 132;

/** Timelines with their uncertainty drawn as hatching at both ends, and the span all rows share as a band. */
export function Gantt({ rows, max, unit, overlap, playhead, ariaLabel }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<string | null>(null);
  const plot = width - LEFT - 16;
  const x = (v: number) => LEFT + (Math.max(0, Math.min(max, v)) / max) * plot;
  const height = rows.length * LANE + 40;
  const active = rows.find((r) => r.key === hover);

  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel}>
        <defs>
          <pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="5" stroke="currentColor" strokeWidth="2" />
          </pattern>
        </defs>
        {ticks(0, max, 6).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={8} y2={rows.length * LANE + 10} className="grid" />
            <text x={x(t)} y={rows.length * LANE + 28} textAnchor="middle" className="tick">
              {t.toLocaleString()} {t === 0 ? unit : ""}
            </text>
          </g>
        ))}
        {overlap && overlap.to > overlap.from && (
          <g>
            <rect x={x(overlap.from)} y={4} width={Math.max(1, x(overlap.to) - x(overlap.from))} height={rows.length * LANE + 8} className="band" />
            <text x={x(overlap.from) + 6} y={16} className="band-label">
              {overlap.label}
            </text>
          </g>
        )}
        {rows.map((r, i) => {
          const y = 12 + i * LANE + (LANE - BAR) / 2;
          return (
            <g
              key={r.key}
              onMouseEnter={() => setHover(r.key)}
              onMouseLeave={() => setHover(null)}
              opacity={hover && hover !== r.key ? 0.45 : 1}
              style={{ color: r.color }}
            >
              <rect x={0} y={y - 10} width={width} height={BAR + 20} fill="transparent" />
              <text x={0} y={y + BAR / 2 + 4} className="lane-label">
                {r.label}
              </text>
              <rect x={x(r.startEarliest)} y={y} width={Math.max(0, x(r.startLatest) - x(r.startEarliest))} height={BAR} fill="url(#hatch)" />
              <rect x={x(r.startLatest)} y={y} width={Math.max(1, x(r.finishEarliest) - x(r.startLatest))} height={BAR} rx={4} fill="currentColor" />
              <rect x={x(r.finishEarliest)} y={y} width={Math.max(0, x(r.finishLatest) - x(r.finishEarliest))} height={BAR} fill="url(#hatch)" />
              {r.marks?.map((m, j) => (
                <line key={j} x1={x(m)} x2={x(m)} y1={y + 2} y2={y + BAR - 2} className="mark" />
              ))}
            </g>
          );
        })}
        {playhead != null && <line x1={x(playhead)} x2={x(playhead)} y1={4} y2={rows.length * LANE + 12} className="playhead" />}
      </svg>
      {active && <div className="chart-tip">{active.tooltip}</div>}
    </div>
  );
}

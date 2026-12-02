"use client";

import { useMemo } from "react";
import { Chart } from "@/components/plot/Chart";
import { fmt } from "@/lib/format";
import { evalGrid, type Activation, type MLP } from "@/lib/ml/mlp";
import { markerPath } from "@/labs/k-means/plots";
import { classColor } from "@/labs/logistic-regression/plots";

export type Box = { lo: [number, number]; hi: [number, number] };

export function boxOf(X: number[][], pad = 0.15): Box {
  const xs = X.map((r) => r[0]);
  const ys = X.map((r) => r[1]);
  const r = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * pad;
  return { lo: [Math.min(...xs) - r, Math.min(...ys) - r], hi: [Math.max(...xs) + r, Math.max(...ys) + r] };
}

const GRID = 48;

/**
 * p(class 1 | x) of the network over the plane. The boundary of an MLP is nonlinear, so it is shown
 * as a grid: every cell is coloured by one exact evaluation at its centre (nothing is interpolated).
 */
export function ProbabilityMap({ X, y, model, act, box, hollow, height = 340, ariaLabel }: { X: number[][]; y: number[]; model: MLP; act: Activation; box: Box; hollow?: boolean[]; height?: number; ariaLabel: string }) {
  const grid = useMemo(() => evalGrid(model, act, box, GRID, GRID), [model, act, box]);
  const cw = (box.hi[0] - box.lo[0]) / GRID;
  const ch = (box.hi[1] - box.lo[1]) / GRID;
  return (
    <div style={{ maxWidth: Math.round(height * 1.2) }}>
      <Chart
        x={{ domain: [box.lo[0], box.hi[0]], label: "x₁" }}
        y={{ domain: [box.lo[1], box.hi[1]], label: "x₂" }}
        height={height}
        ariaLabel={ariaLabel}
        legend={[
          { label: "class 0", color: classColor(0), kind: "dot" },
          { label: "class 1", color: classColor(1), kind: "dot" },
          { label: `p(class 1 | x), one evaluation per cell (${GRID}×${GRID})`, color: classColor(1), kind: "area" },
        ]}
        hover={{
          points: X.map((x, i) => ({
            x: x[0],
            y: x[1],
            content: (
              <div className="font-mono tabular-nums">
                <div className="font-sans font-medium">class {y[i]}{hollow?.[i] ? " (test)" : ""}</div>
                <div>
                  x = ({fmt(x[0], 2)}, {fmt(x[1], 2)})
                </div>
              </div>
            ),
          })),
        }}
      >
        {(s) => (
          <g clipPath={`url(#${s.clipId})`}>
            {grid.pts.map((pt, k) => {
              const p = grid.p[k];
              return <rect key={k} x={s.x(pt[0] - cw / 2)} y={s.y(pt[1] + ch / 2)} width={s.x(pt[0] + cw / 2) - s.x(pt[0] - cw / 2) + 0.5} height={s.y(pt[1] - ch / 2) - s.y(pt[1] + ch / 2) + 0.5} fill={classColor(p >= 0.5 ? 1 : 0)} fillOpacity={0.05 + 0.3 * Math.abs(p - 0.5) * 2} shapeRendering="crispEdges" />;
            })}
            {X.map((x, i) => (
              <path key={i} d={markerPath(y[i], 3.4)} transform={`translate(${s.x(x[0])},${s.y(x[1])})`} fill={hollow?.[i] ? "var(--surface)" : classColor(y[i])} stroke={hollow?.[i] ? classColor(y[i]) : "var(--surface)"} strokeWidth={hollow?.[i] ? 1.4 : 0.7} />
            ))}
          </g>
        )}
      </Chart>
    </div>
  );
}

const TILE = 26;

/**
 * What each hidden unit computes: aⱼ(x) = φ(w·x + bⱼ) over the plane, one small map per unit,
 * coloured by sign and size of the activation, with the sign of its outgoing weight w₂ⱼ.
 */
export function UnitMaps({ model, act, box, X }: { model: MLP; act: Activation; box: Box; X: number[][] }) {
  const grid = useMemo(() => evalGrid(model, act, box, TILE, TILE), [model, act, box]);
  const H = model.b1.length;
  const maxA = act === "relu" ? Math.max(1e-9, ...grid.A1.flat()) : 1;
  const size = 104;
  const px = (v: number, i: 0 | 1) => (i === 0 ? ((v - box.lo[0]) / (box.hi[0] - box.lo[0])) * size : size - ((v - box.lo[1]) / (box.hi[1] - box.lo[1])) * size);
  return (
    <div>
      <div className="flex flex-wrap gap-3" role="list" aria-label="Activation of each hidden unit over the input plane">
        {Array.from({ length: H }, (_, j) => {
          const dead = act === "relu" && grid.A1.every((r) => r[j] <= 0);
          return (
            <figure key={j} role="listitem" className="m-0 text-[11px] text-fg-3">
              <svg width={size} height={size} className="rounded border border-line" aria-label={`hidden unit ${j + 1}`}>
                {grid.A1.map((r, k) => {
                  const a = r[j] / maxA;
                  const c = k % TILE;
                  const row = Math.floor(k / TILE);
                  return <rect key={k} x={(c * size) / TILE} y={(row * size) / TILE} width={size / TILE + 0.3} height={size / TILE + 0.3} fill={a >= 0 ? "var(--viz-run-1)" : "var(--viz-run-3)"} fillOpacity={Math.min(1, Math.abs(a)) * 0.8} shapeRendering="crispEdges" />;
                })}
                {X.slice(0, 80).map((x, i) => (
                  <circle key={i} cx={px(x[0], 0)} cy={px(x[1], 1)} r={1.1} fill="var(--fg-3)" />
                ))}
              </svg>
              <figcaption className="mt-0.5 text-center tabular-nums">
                unit {j + 1} · w₂ = {fmt(model.W2[j], 2)}
                {dead && <span className="block font-medium text-bad">dead: 0 everywhere</span>}
              </figcaption>
            </figure>
          );
        })}
      </div>
      <p className="mt-1 text-[11.5px] text-fg-3">
        {act === "tanh" ? "Orange: activation near +1, purple: near −1, light: near 0." : `Orange: activation from 0 (light) to ${fmt(maxA, 2)} (dark).`} Each unit is a soft step along one line; the output layer adds them with weights w₂.
      </p>
    </div>
  );
}

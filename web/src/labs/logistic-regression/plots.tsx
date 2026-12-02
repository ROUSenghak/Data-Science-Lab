"use client";

import { useMemo } from "react";
import { Chart, linePath, type LegendItem } from "@/components/plot/Chart";
import { fmt } from "@/lib/format";
import { bceLogit, dot, levelLine, logit, probabilityBands, sigmoid, type LogReg, type Pt } from "@/lib/ml/logreg";
import type { CalibrationBin, RocPoint } from "@/lib/ml/metrics";
import { clusterColor, markerPath, plotDomain } from "@/labs/k-means/plots";

/* Class identity: class 0 = slot 1 (blue circle), class 1 = slot 2 (orange square), as in the K-Means plots. */
export const classColor = (c: number) => clusterColor(c);

export function ClassSwatch({ c, hollow = false }: { c: number; hollow?: boolean }) {
  return (
    <svg width={12} height={12} viewBox="-7 -7 14 14" aria-hidden className="inline-block shrink-0 align-[-2px]">
      <path d={markerPath(c, 4.6)} fill={hollow ? "none" : classColor(c)} stroke={classColor(c)} strokeWidth={hollow ? 1.6 : 0} />
    </svg>
  );
}

const BAND_LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9];

/** Fill of the band [lo, hi]: the colour of the more likely class, stronger as p moves away from ½. */
function bandFill(lo: number, hi: number) {
  const mid = (lo + hi) / 2;
  const strength = Math.abs(mid - 0.5) * 2; // 0 … 1
  return { fill: classColor(mid > 0.5 ? 1 : 0), opacity: 0.04 + 0.2 * strength };
}

export const domain2D = (X: number[][]) => plotDomain(X.map((r) => [r[0], r[1]] as [number, number]));

/**
 * Two-class scatter with, optionally, a model's probability bands (exact strips between the lines
 * z = logit(p)), its decision line p = t, and the generating model's p = ½ line for comparison.
 */
export function ClassPlot({
  X,
  y,
  model,
  threshold = 0.5,
  truth,
  hollow,
  domain,
  height = 340,
  ariaLabel,
  axes = ["x₁", "x₂"],
  classNames = ["class 0", "class 1"],
  curve,
  curveLabel,
}: {
  X: number[][];
  y: number[];
  model?: LogReg | null;
  threshold?: number;
  /** The data-generating (Bayes-optimal) model, drawn as a dashed p = ½ line. */
  truth?: LogReg | null;
  /** Points drawn hollow (e.g. held-out test rows). */
  hollow?: boolean[];
  domain: { lo: [number, number]; hi: [number, number] };
  height?: number;
  ariaLabel: string;
  axes?: [string, string];
  classNames?: [string, string];
  /** A nonlinear decision boundary as polylines (e.g. with an x₁x₂ feature), drawn instead of the line. */
  curve?: Pt[][];
  curveLabel?: string;
}) {
  const box = useMemo(() => {
    const s = Math.max(domain.hi[0] - domain.lo[0], domain.hi[1] - domain.lo[1]);
    return { lo: [domain.lo[0] - 3 * s, domain.lo[1] - 3 * s] as Pt, hi: [domain.hi[0] + 3 * s, domain.hi[1] + 3 * s] as Pt };
  }, [domain]);
  const finite = model && [...model.w, model.b].every(Number.isFinite);
  const bands = useMemo(() => (finite && model ? probabilityBands(model, BAND_LEVELS, box) : []), [finite, model, box]);
  const line = finite && model ? levelLine(model, logit(threshold), box) : null;
  const tline = truth ? levelLine(truth, 0, box) : null;

  const legend: LegendItem[] = [
    { label: classNames[0], color: classColor(0), kind: "dot" },
    { label: classNames[1], color: classColor(1), kind: "dot" },
    ...(line ? [{ label: threshold === 0.5 ? "decision line p = ½" : `decision line p = ${fmt(threshold, 2)}`, color: "var(--fg)", kind: "line" as const }] : []),
    ...(curve ? [{ label: curveLabel ?? "decision boundary", color: "var(--fg)", kind: "line" as const }] : []),
    ...(tline ? [{ label: "true boundary (generating model)", color: "var(--fg-3)", kind: "dashed" as const }] : []),
    ...(bands.length ? [{ label: "shading: p(class 1 | x), bands of 0.2", color: classColor(1), kind: "area" as const }] : []),
  ];

  const hover = X.map((x, i) => {
    const z = finite && model ? dot(model.w, x) + model.b : null;
    return {
      x: x[0],
      y: x[1],
      content: (
        <div className="font-mono tabular-nums">
          <div className="flex items-center gap-1 font-sans font-medium">
            <ClassSwatch c={y[i]} hollow={hollow?.[i]} /> {classNames[y[i]]}
            {hollow?.[i] ? <span className="font-normal text-fg-3"> (test)</span> : null}
          </div>
          <div>
            x = ({fmt(x[0], 3)}, {fmt(x[1], 3)})
          </div>
          {z != null && (
            <>
              <div>z = {fmt(z, 3)}</div>
              <div>p = σ(z) = {fmt(sigmoid(z), 3)}</div>
              <div>−log p(yᵢ) = {fmt(bceLogit(z, y[i]), 3)}</div>
            </>
          )}
        </div>
      ),
    };
  });

  // Equal aspect keeps the boundary's angle true; capping the width keeps a wide panel from
  // stretching the x range far beyond the data.
  return (
    <div style={{ maxWidth: Math.round(height * 1.75) }}>
    <Chart
      x={{ domain: [domain.lo[0], domain.hi[0]], label: axes[0] }}
      y={{ domain: [domain.lo[1], domain.hi[1]], label: axes[1] }}
      aspect="equal"
      height={height}
      ariaLabel={ariaLabel}
      legend={legend}
      hover={{ points: hover }}
      table={{ columns: [axes[0], axes[1], "class", ...(finite ? ["p(class 1)"] : [])], rows: X.map((x, i) => [fmt(x[0], 4), fmt(x[1], 4), y[i], ...(finite && model ? [fmt(sigmoid(dot(model.w, x) + model.b), 4)] : [])]) }}
    >
      {(s) => (
        <g clipPath={`url(#${s.clipId})`}>
          {bands.map((b) => {
            const { fill, opacity } = bandFill(b.lo, b.hi);
            return <path key={b.lo} d={linePath(b.poly, s) + "Z"} fill={fill} fillOpacity={opacity} stroke="none" />;
          })}
          {tline && <path d={linePath(tline, s)} stroke="var(--fg-3)" strokeWidth={1.5} strokeDasharray="6 4" />}
          {line && <path d={linePath(line, s)} stroke="var(--fg)" strokeWidth={2} />}
          {curve?.map((c, k) => <path key={k} d={linePath(c, s)} stroke="var(--fg)" strokeWidth={2} fill="none" />)}
          {X.map((x, i) => (
            <path
              key={i}
              d={markerPath(y[i], 3.6)}
              transform={`translate(${s.x(x[0])},${s.y(x[1])})`}
              fill={hollow?.[i] ? "var(--surface)" : classColor(y[i])}
              stroke={hollow?.[i] ? classColor(y[i]) : "var(--surface)"}
              strokeWidth={hollow?.[i] ? 1.5 : 0.8}
            />
          ))}
        </g>
      )}
    </Chart>
    </div>
  );
}

/** One feature against the probability (or the log-odds): data at 0 and 1, the curve σ(wx + b) or the line wx + b. */
export function SigmoidPlot({
  x,
  y,
  w,
  b,
  mode,
  height = 280,
  xLabel,
  classNames,
}: {
  x: number[];
  y: number[];
  w: number;
  b: number;
  mode: "probability" | "log-odds";
  height?: number;
  xLabel: string;
  classNames: [string, string];
}) {
  const lo = Math.min(...x);
  const hi = Math.max(...x);
  const xDom: [number, number] = [lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05];
  const curve: Pt[] = Array.from({ length: 241 }, (_, k) => {
    const v = xDom[0] + ((xDom[1] - xDom[0]) * k) / 240;
    const z = w * v + b;
    return [v, mode === "probability" ? sigmoid(z) : z];
  });
  const zs = x.map((v) => w * v + b);
  const zMax = Math.max(4, ...zs.map(Math.abs).filter(Number.isFinite));
  const yDom: [number, number] = mode === "probability" ? [-0.08, 1.08] : [-Math.min(zMax, 12), Math.min(zMax, 12)];
  // Deterministic vertical spread of the 0/1 points so that overlapping points stay visible.
  const jitter = (i: number) => (((i * 2654435761) % 997) / 997 - 0.5) * 0.06;
  const yPos = (i: number) => (mode === "probability" ? y[i] + jitter(i) : y[i] ? yDom[1] * 0.92 : yDom[0] * 0.92);
  const xHalf = w !== 0 ? -b / w : null;

  return (
    <Chart
      x={{ domain: xDom, label: xLabel }}
      y={{ domain: yDom, label: mode === "probability" ? "p(malignant | x) = σ(wx + b)" : "log-odds z = wx + b" }}
      height={height}
      ariaLabel={`Data and the fitted ${mode} curve`}
      legend={[
        { label: classNames[0], color: classColor(0), kind: "dot" },
        { label: classNames[1], color: classColor(1), kind: "dot" },
        { label: mode === "probability" ? "σ(wx + b)" : "wx + b", color: "var(--viz-model)", kind: "line" },
      ]}
      hover={{
        points: x.map((v, i) => ({
          x: v,
          y: yPos(i),
          content: (
            <div className="font-mono tabular-nums">
              <div className="font-sans font-medium">{classNames[y[i]]}</div>
              <div>x = {fmt(v, 2)}</div>
              <div>z = {fmt(zs[i], 3)}, p = {fmt(sigmoid(zs[i]), 3)}</div>
              <div>loss −log p(yᵢ) = {fmt(bceLogit(zs[i], y[i]), 3)}</div>
            </div>
          ),
        })),
      }}
    >
      {(s) => (
        <g clipPath={`url(#${s.clipId})`}>
          {mode === "probability" ? (
            <line x1={0} x2={s.width} y1={s.y(0.5)} y2={s.y(0.5)} stroke="var(--viz-axis)" strokeDasharray="3 3" />
          ) : (
            <line x1={0} x2={s.width} y1={s.y(0)} y2={s.y(0)} stroke="var(--viz-axis)" strokeDasharray="3 3" />
          )}
          {xHalf != null && xHalf > xDom[0] && xHalf < xDom[1] && <line x1={s.x(xHalf)} x2={s.x(xHalf)} y1={0} y2={s.height} stroke="var(--fg-3)" strokeDasharray="5 4" />}
          {x.map((v, i) => (
            <path key={i} d={markerPath(y[i], 3)} transform={`translate(${s.x(v)},${s.y(yPos(i))})`} fill={classColor(y[i])} fillOpacity={0.55} />
          ))}
          <path d={linePath(curve, s)} stroke="var(--viz-model)" strokeWidth={2.2} fill="none" />
        </g>
      )}
    </Chart>
  );
}

/** ROC curve with the chance diagonal and the operating point of the current threshold. */
export function RocPlot({ roc, point, height = 260 }: { roc: RocPoint[]; point: { fpr: number; tpr: number } | null; height?: number }) {
  return (
    <Chart
      x={{ domain: [0, 1], label: "false-positive rate (1 − specificity)" }}
      y={{ domain: [0, 1], label: "true-positive rate (recall)" }}
      height={height}
      ariaLabel="ROC curve of the test-set probabilities"
      legend={[
        { label: "ROC (test set)", color: "var(--viz-model)", kind: "line" },
        { label: "chance", color: "var(--viz-axis)", kind: "dashed" },
        { label: "current threshold", color: "var(--viz-residual)", kind: "dot" },
      ]}
      hover={{
        points: roc.map((r) => ({
          x: r.fpr,
          y: r.tpr,
          content: (
            <div className="font-mono tabular-nums">
              <div>t = {Number.isFinite(r.threshold) ? fmt(r.threshold, 3) : "∞"}</div>
              <div>FPR = {fmt(r.fpr, 3)}, TPR = {fmt(r.tpr, 3)}</div>
            </div>
          ),
        })),
      }}
      table={{ columns: ["threshold", "FPR", "TPR"], rows: roc.map((r) => [Number.isFinite(r.threshold) ? fmt(r.threshold, 4) : "∞", fmt(r.fpr, 4), fmt(r.tpr, 4)]) }}
    >
      {(s) => (
        <g>
          <line x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} stroke="var(--viz-axis)" strokeDasharray="5 4" />
          <path d={linePath(roc.map((r) => [r.fpr, r.tpr]), s)} stroke="var(--viz-model)" strokeWidth={2} fill="none" />
          {point && <circle cx={s.x(point.fpr)} cy={s.y(point.tpr)} r={5} fill="var(--viz-residual)" stroke="var(--surface)" strokeWidth={2} />}
        </g>
      )}
    </Chart>
  );
}

/** Reliability diagram: observed fraction of positives against mean predicted probability, per bin. */
export function CalibrationPlot({ bins, height = 260 }: { bins: CalibrationBin[]; height?: number }) {
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  return (
    <Chart
      x={{ domain: [0, 1], label: "mean predicted probability in the bin" }}
      y={{ domain: [0, 1], label: "observed fraction positive" }}
      height={height}
      ariaLabel="Reliability diagram of the test-set probabilities"
      legend={[
        { label: "bins of width 0.1 (area ∝ count)", color: "var(--viz-model)", kind: "dot" },
        { label: "perfect calibration", color: "var(--viz-axis)", kind: "dashed" },
      ]}
      hover={{
        points: bins.map((b) => ({
          x: b.meanP,
          y: b.fracPos,
          content: (
            <div className="font-mono tabular-nums">
              <div>
                bin [{fmt(b.lo, 1)}, {fmt(b.hi, 1)}]: {b.count} rows
              </div>
              <div>mean p = {fmt(b.meanP, 3)}</div>
              <div>fraction positive = {fmt(b.fracPos, 3)}</div>
            </div>
          ),
        })),
      }}
      table={{ columns: ["bin", "rows", "mean p", "fraction positive"], rows: bins.map((b) => [`${fmt(b.lo, 1)}–${fmt(b.hi, 1)}`, b.count, fmt(b.meanP, 4), fmt(b.fracPos, 4)]) }}
    >
      {(s) => (
        <g>
          <line x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} stroke="var(--viz-axis)" strokeDasharray="5 4" />
          <path d={linePath(bins.map((b) => [b.meanP, b.fracPos]), s)} stroke="var(--viz-model)" strokeWidth={1.5} fill="none" />
          {bins.map((b) => (
            <circle key={b.lo} cx={s.x(b.meanP)} cy={s.y(b.fracPos)} r={3 + 7 * Math.sqrt(b.count / maxCount)} fill="var(--viz-model)" fillOpacity={0.75} stroke="var(--surface)" />
          ))}
        </g>
      )}
    </Chart>
  );
}

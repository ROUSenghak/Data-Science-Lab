import type { ReactNode } from "react";
import { sketchArrow, sketchEllipse, sketchRect, sketchRectFill, type Pt } from "@/lib/sketch/rough";

/**
 * Hand-drawn conceptual diagrams. Usable in server and client components (no hooks).
 *
 * Semantic colours (globals.css, --sem-*), used identically in every diagram:
 *   data   grey    observed data and fixed quantities
 *   param  blue    parameters estimated from data
 *   op     teal    operations and computed quantities
 *   hyper  orange  hyperparameters and experimental controls
 *   grad   purple  gradients and backward flow (always dashed)
 * Colour is never the only cue: every node is labelled, and backward flow is dashed.
 */
export type Tone = "data" | "param" | "op" | "hyper" | "grad" | "ink";

export const toneColor = (t: Tone) => (t === "ink" ? "var(--sketch-ink)" : `var(--sem-${t})`);
const toneFill = (t: Tone, pct = 9) => `color-mix(in srgb, ${toneColor(t)} ${pct}%, transparent)`;

export function SketchFigure({
  width,
  height,
  title,
  description,
  minWidth = 560,
  legend,
  children,
}: {
  /** viewBox size; the SVG scales to the column width. */
  width: number;
  height: number;
  /** Accessible name. */
  title: string;
  /** Text alternative describing what the diagram shows. */
  description: string;
  /** Below this width the figure scrolls horizontally instead of shrinking its labels further. */
  minWidth?: number;
  legend?: Tone[];
  children: ReactNode;
}) {
  const id = `sk-${title.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}`;
  return (
    <div className="my-6">
      <div className="overflow-x-auto">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby={`${id}-t ${id}-d`} style={{ minWidth, maxWidth: width }} className="h-auto w-full" fill="none" strokeLinecap="round" strokeLinejoin="round">
          <title id={`${id}-t`}>{title}</title>
          <desc id={`${id}-d`}>{description}</desc>
          {children}
        </svg>
      </div>
      {legend && <SketchLegend tones={legend} />}
    </div>
  );
}

const LEGEND: Record<Tone, string> = {
  data: "observed data / fixed",
  param: "estimated parameters",
  op: "operation / computed value",
  hyper: "hyperparameter",
  grad: "gradient (backward, dashed)",
  ink: "",
};

export function SketchLegend({ tones }: { tones: Tone[] }) {
  return (
    <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[12px] text-fg-3" aria-label="Diagram colours">
      {tones.map((t) => (
        <li key={t} className="flex items-center gap-1.5">
          <svg width="18" height="10" aria-hidden>
            <line x1="1" y1="5" x2="17" y2="5" stroke={toneColor(t)} strokeWidth="2" strokeDasharray={t === "grad" ? "4 3" : undefined} />
          </svg>
          {LEGEND[t]}
        </li>
      ))}
    </ul>
  );
}

/** HTML (and KaTeX) placed in diagram coordinates. */
export function SketchLabel({ x, y, w, h, children, note = false, align = "center" }: { x: number; y: number; w: number; h: number; children: ReactNode; note?: boolean; align?: "center" | "left" }) {
  return (
    <foreignObject x={x} y={y} width={w} height={h}>
      <div className={note ? "sketch-note" : "sketch-label"} style={align === "left" ? { justifyContent: "flex-start", textAlign: "left" } : note ? { textAlign: "center" } : undefined}>
        {children}
      </div>
    </foreignObject>
  );
}

export function SketchBox({ id, x, y, w, h, tone = "op", children, dashed = false }: { id: string; x: number; y: number; w: number; h: number; tone?: Tone; children?: ReactNode; dashed?: boolean }) {
  return (
    <g>
      <path d={sketchRectFill(x, y, w, h, id)} fill={toneFill(tone)} stroke="none" />
      <path d={sketchRect(x, y, w, h, id)} stroke={toneColor(tone)} strokeWidth={1.6} strokeDasharray={dashed ? "6 4" : undefined} />
      {children && (
        <SketchLabel x={x + 4} y={y + 2} w={w - 8} h={h - 4}>
          {children}
        </SketchLabel>
      )}
    </g>
  );
}

export function SketchEllipse({ id, cx, cy, rx, ry, tone = "param", children }: { id: string; cx: number; cy: number; rx: number; ry: number; tone?: Tone; children?: ReactNode }) {
  const d = sketchEllipse(cx, cy, rx, ry, id);
  return (
    <g>
      <ellipse cx={cx} cy={cy} rx={rx} ry={ry} fill={toneFill(tone)} stroke="none" />
      <path d={d} stroke={toneColor(tone)} strokeWidth={1.6} />
      {children && (
        <SketchLabel x={cx - rx + 6} y={cy - ry + 2} w={2 * rx - 12} h={2 * ry - 4}>
          {children}
        </SketchLabel>
      )}
    </g>
  );
}

/** A decision node (diamond). */
export function SketchDiamond({ id, cx, cy, w, h, tone = "op", children }: { id: string; cx: number; cy: number; w: number; h: number; tone?: Tone; children?: ReactNode }) {
  const pts: Pt[] = [
    { x: cx, y: cy - h / 2 },
    { x: cx + w / 2, y: cy },
    { x: cx, y: cy + h / 2 },
    { x: cx - w / 2, y: cy },
    { x: cx, y: cy - h / 2 },
  ];
  const { shaft } = sketchArrow(pts, id);
  return (
    <g>
      <path d={`M${pts.slice(0, 4).map((p) => `${p.x} ${p.y}`).join("L")}Z`} fill={toneFill(tone)} stroke="none" />
      <path d={shaft} stroke={toneColor(tone)} strokeWidth={1.6} />
      {children && (
        <SketchLabel x={cx - w / 2 + 14} y={cy - h / 2 + 6} w={w - 28} h={h - 12}>
          {children}
        </SketchLabel>
      )}
    </g>
  );
}

/**
 * Arrow along `points` (see sketchArrow). Forward flow is solid; set `dashed` for backward
 * (gradient) flow. `label` is placed at `labelAt` (top-left corner of a 120 × 28 box by default).
 */
export function SketchArrow({
  id,
  points,
  tone = "ink",
  dashed = false,
  curve = false,
  label,
  labelAt,
  labelSize = [120, 28],
}: {
  id: string;
  points: Pt[];
  tone?: Tone;
  dashed?: boolean;
  curve?: boolean;
  label?: ReactNode;
  labelAt?: Pt;
  labelSize?: [number, number];
}) {
  const { shaft, head } = sketchArrow(points, id, { curve });
  const c = toneColor(tone);
  return (
    <g>
      <path d={shaft} stroke={c} strokeWidth={1.5} strokeDasharray={dashed ? "6 4" : undefined} />
      <path d={head} stroke={c} strokeWidth={1.5} />
      {label && labelAt && (
        <SketchLabel x={labelAt.x} y={labelAt.y} w={labelSize[0]} h={labelSize[1]} note>
          {label}
        </SketchLabel>
      )}
    </g>
  );
}

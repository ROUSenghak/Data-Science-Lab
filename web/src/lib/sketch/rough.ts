/**
 * Hand-drawn ("sketch") geometry for conceptual diagrams, in the spirit of Excalidraw / Rough.js
 * but limited to what the diagrams need: lines, rectangles, ellipses and arrows.
 *
 * Every shape is a pure function of its geometry and a string id: the jitter comes from a PRNG
 * seeded by the id, so a diagram renders identically on the server, on the client and after every
 * state update (no flicker when a dynamic diagram changes one label).
 *
 * Only conceptual diagrams use this. Numerical plots are drawn exactly (components/plot).
 */
import { mulberry32 } from "@/lib/ml/random";

export interface Pt {
  x: number;
  y: number;
}

/** FNV-1a hash of a string: the seed of a shape. */
export function seedOf(id: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < id.length; i++) {
    h ^= id.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

type Rand = () => number;
/** Uniform in [−a, a]. */
const jit = (r: Rand, a: number) => (r() * 2 - 1) * a;
const f = (v: number) => Math.round(v * 100) / 100;

/**
 * One stroke from a to b: endpoints moved by at most `amp`/2, the middle bowed sideways by at most
 * `amp` (capped relative to the length, so short strokes stay straight).
 */
function stroke(a: Pt, b: Pt, r: Rand, amp: number, overshoot = 0): string {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const o0 = overshoot * r();
  const o1 = overshoot * r();
  const p0 = { x: a.x - ux * o0 + jit(r, amp / 2), y: a.y - uy * o0 + jit(r, amp / 2) };
  const p1 = { x: b.x + ux * o1 + jit(r, amp / 2), y: b.y + uy * o1 + jit(r, amp / 2) };
  const bow = jit(r, Math.min(amp, len * 0.015 + 0.4));
  const t = 0.5 + jit(r, 0.12);
  const c = { x: a.x + dx * t - uy * bow, y: a.y + dy * t + ux * bow };
  return `M${f(p0.x)} ${f(p0.y)}Q${f(c.x)} ${f(c.y)} ${f(p1.x)} ${f(p1.y)}`;
}

export function sketchLine(a: Pt, b: Pt, id: string, amp = 1.2): string {
  return stroke(a, b, mulberry32(seedOf(id)), amp);
}

/** Four strokes with slightly crossing corners, as when a box is drawn by hand. */
export function sketchRect(x: number, y: number, w: number, h: number, id: string, amp = 1.2): string {
  const r = mulberry32(seedOf(id));
  const c = [
    { x, y },
    { x: x + w, y },
    { x: x + w, y: y + h },
    { x, y: y + h },
  ];
  return [0, 1, 2, 3].map((k) => stroke(c[k], c[(k + 1) % 4], r, amp, 2.5)).join("");
}

/** A closed outline for fills: the plain rectangle with its corners moved slightly. */
export function sketchRectFill(x: number, y: number, w: number, h: number, id: string): string {
  const r = mulberry32(seedOf(id + ":fill"));
  const p = [
    [x, y],
    [x + w, y],
    [x + w, y + h],
    [x, y + h],
  ].map(([px, py]) => `${f(px + jit(r, 1))} ${f(py + jit(r, 1))}`);
  return `M${p.join("L")}Z`;
}

/**
 * An ellipse drawn in one movement: the radius wobbles by ≈1.5 % and the stroke runs a little past
 * its starting point, like a hand-drawn loop.
 */
export function sketchEllipse(cx: number, cy: number, rx: number, ry: number, id: string): string {
  const r = mulberry32(seedOf(id));
  const n = 18;
  const start = r() * Math.PI * 2;
  const sweep = Math.PI * 2 + 0.35;
  const pts: Pt[] = [];
  for (let k = 0; k <= n; k++) {
    const a = start + (sweep * k) / n;
    const s = 1 + jit(r, 0.015);
    pts.push({ x: cx + rx * s * Math.cos(a), y: cy + ry * s * Math.sin(a) });
  }
  return smooth(pts);
}

/** Catmull-Rom spline through the points, as cubic Bézier segments. */
function smooth(p: Pt[]): string {
  let d = `M${f(p[0].x)} ${f(p[0].y)}`;
  for (let i = 0; i < p.length - 1; i++) {
    const p0 = p[Math.max(0, i - 1)];
    const p1 = p[i];
    const p2 = p[i + 1];
    const p3 = p[Math.min(p.length - 1, i + 2)];
    const c1 = { x: p1.x + (p2.x - p0.x) / 6, y: p1.y + (p2.y - p0.y) / 6 };
    const c2 = { x: p2.x - (p3.x - p1.x) / 6, y: p2.y - (p3.y - p1.y) / 6 };
    d += `C${f(c1.x)} ${f(c1.y)} ${f(c2.x)} ${f(c2.y)} ${f(p2.x)} ${f(p2.y)}`;
  }
  return d;
}

/**
 * An arrow along `points`. Two points: a straight stroke. Three points with `curve`: a quadratic
 * Bézier with the middle point as control. More points: a polyline. The head is two short strokes
 * along the direction of the last segment (the tangent, for a curve).
 */
export function sketchArrow(points: Pt[], id: string, opts: { curve?: boolean; head?: number } = {}): { shaft: string; head: string; end: Pt } {
  const r = mulberry32(seedOf(id));
  const head = opts.head ?? 9;
  let shaft: string;
  let from: Pt;
  const end = points[points.length - 1];
  if (opts.curve && points.length === 3) {
    const [a, c, b] = points;
    shaft = `M${f(a.x + jit(r, 0.6))} ${f(a.y + jit(r, 0.6))}Q${f(c.x)} ${f(c.y)} ${f(b.x)} ${f(b.y)}`;
    from = c;
  } else {
    shaft = points
      .slice(1)
      .map((p, k) => stroke(points[k], p, r, 1.1))
      .join("");
    from = points[points.length - 2];
  }
  const ang = Math.atan2(end.y - from.y, end.x - from.x);
  const wing = (s: number) => {
    const a = ang + Math.PI + s * (0.42 + jit(r, 0.05));
    const l = head * (1 + jit(r, 0.08));
    return `M${f(end.x)} ${f(end.y)}L${f(end.x + l * Math.cos(a))} ${f(end.y + l * Math.sin(a))}`;
  };
  return { shaft, head: wing(1) + wing(-1), end };
}

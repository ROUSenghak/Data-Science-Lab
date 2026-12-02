/**
 * Synthetic two-class datasets in 2-D, seeded (mulberry32 + Box–Muller). Each generator's process is
 * transcribed in lib/data/synthetic.ts (logregSyntheticSpec); keep the two in sync.
 */
import type { ClassData, LogReg } from "./logreg";
import { createRng, mulberry32 } from "./random";

export type ClassDataKind = "gaussian" | "separable" | "xor";

export interface GaussianConfig {
  n: number;
  /** Distance between the two class means. */
  separation: number;
  /** Fraction of class 1 (exact count: round(f · n)). */
  positiveFraction: number;
  seed: number;
}

const SQRT1_2 = Math.SQRT1_2;

/** Fisher–Yates shuffle of rows and labels together, so the classes are interleaved. */
function shuffle(d: ClassData, seed: number): ClassData {
  const rnd = mulberry32(seed ^ 0x9e3779b9);
  const idx = d.y.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return { X: idx.map((i) => d.X[i]), y: idx.map((i) => d.y[i]) };
}

/**
 * Two Gaussian classes with identity covariance and means ±(s/2)·(1, 1)/√2. Logistic regression is
 * correctly specified here: the true log-odds are exactly linear (see `gaussianBayes`).
 */
export function generateGaussian(cfg: GaussianConfig): ClassData {
  const rng = createRng(cfg.seed);
  const nPos = Math.floor(cfg.positiveFraction * cfg.n + 0.5);
  const h = (cfg.separation / 2) * SQRT1_2;
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < cfg.n; i++) {
    const c = i < nPos ? 1 : 0;
    const m = c ? h : -h;
    X.push([m + rng.normal(0, 1), m + rng.normal(0, 1)]);
    y.push(c);
  }
  return shuffle({ X, y }, cfg.seed);
}

/**
 * The Bayes-optimal model for `generateGaussian`: log p(1|x)/p(0|x) = (μ₁ − μ₀)ᵀx + log(π/(1 − π))
 * (the quadratic terms cancel because both classes have covariance I and ‖μ₁‖ = ‖μ₀‖).
 */
export function gaussianBayes(cfg: Pick<GaussianConfig, "separation" | "positiveFraction" | "n">): LogReg {
  const pi = Math.floor(cfg.positiveFraction * cfg.n + 0.5) / cfg.n;
  const a = cfg.separation * SQRT1_2;
  return { w: [a, a], b: Math.log(pi / (1 - pi)) };
}

/** Unit normal of the separating line of `generateSeparable`. */
export const SEPARABLE_NORMAL: [number, number] = [0.8, 0.6];

/**
 * Linearly separable data: uniform in [−3, 3]², labelled by the sign of u·x with u = (0.8, 0.6),
 * and every point within `margin` of the line u·x = 0 rejected. Any such dataset is separable.
 */
export function generateSeparable(n: number, margin: number, seed: number): ClassData {
  const rng = createRng(seed);
  const X: number[][] = [];
  const y: number[] = [];
  while (X.length < n) {
    const p = [rng.uniform(-3, 3), rng.uniform(-3, 3)];
    const s = SEPARABLE_NORMAL[0] * p[0] + SEPARABLE_NORMAL[1] * p[1];
    if (Math.abs(s) < margin) continue;
    X.push(p);
    y.push(s > 0 ? 1 : 0);
  }
  return { X, y };
}

/** XOR: four Gaussian blobs at (±1.5, ±1.5) with standard deviation `spread`; class 1 where the blob centre has x₁x₂ > 0. */
export function generateXor(n: number, spread: number, seed: number): ClassData {
  const rng = createRng(seed);
  const centres: [number, number, number][] = [
    [1.5, 1.5, 1],
    [-1.5, -1.5, 1],
    [-1.5, 1.5, 0],
    [1.5, -1.5, 0],
  ];
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const [cx, cy, c] = centres[i % 4];
    X.push([cx + rng.normal(0, spread), cy + rng.normal(0, spread)]);
    y.push(c);
  }
  return shuffle({ X, y }, seed);
}

/** Append the product feature x₁·x₂ (feature engineering that makes XOR linearly separable in 3-D). */
export const withProduct = (d: ClassData): ClassData => ({ X: d.X.map(([a, b]) => [a, b, a * b]), y: d.y });

/**
 * Two interleaved half-circles (as scikit-learn's make_moons), centred: class 0 is (cos t, sin t),
 * class 1 is (1 − cos t, ½ − sin t), t ~ U(0, π), then shifted by (−½, −¼), plus N(0, noise²) per coordinate.
 */
export function generateMoons(n: number, noise: number, seed: number): ClassData {
  const rng = createRng(seed);
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = rng.uniform(0, Math.PI);
    const [a, b] = c === 0 ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 0.5 - Math.sin(t)];
    X.push([a - 0.5 + rng.normal(0, noise), b - 0.25 + rng.normal(0, noise)]);
    y.push(c);
  }
  return shuffle({ X, y }, seed);
}

/** Two concentric circles: class 0 on radius 1.6, class 1 on radius 0.7, angle ~ U(0, 2π), plus N(0, noise²). */
export function generateCircles(n: number, noise: number, seed: number): ClassData {
  const rng = createRng(seed);
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const r = c === 0 ? 1.6 : 0.7;
    const t = rng.uniform(0, 2 * Math.PI);
    X.push([r * Math.cos(t) + rng.normal(0, noise), r * Math.sin(t) + rng.normal(0, noise)]);
    y.push(c);
  }
  return shuffle({ X, y }, seed);
}

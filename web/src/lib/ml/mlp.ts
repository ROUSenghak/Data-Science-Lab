/**
 * A multilayer perceptron with one hidden layer for binary classification, written out by hand:
 *   Z₁ = X W₁ + b₁   (n×H),   A₁ = φ(Z₁),   z = A₁ w₂ + b₂   (n),   p = σ(z)
 *   L  = (1/n) Σ softplus(zᵢ) − yᵢ zᵢ          (the cross-entropy of logistic regression)
 * Backpropagation applies the chain rule layer by layer, from L back to W₁:
 *   δ = (p − y)/n,  ∇w₂ = A₁ᵀδ,  ∇b₂ = Σδ,  Δ = (δ w₂ᵀ) ⊙ φ'(Z₁),  ∇W₁ = XᵀΔ,  ∇b₁ = Σᵢ Δᵢ.
 * Shapes follow the NumPy template mlp_numpy.py: W₁ is d×H (column j = weights into hidden unit j).
 */
import { softplus, sigmoid } from "./logreg";
import { createRng } from "./random";

export type Activation = "tanh" | "relu" | "sigmoid";

export interface MLP {
  /** d × H. */
  W1: number[][];
  /** H. */
  b1: number[];
  /** H. */
  W2: number[];
  b2: number;
}

export const ACT: Record<Activation, { f: (z: number) => number; /** φ'(z) from z and a = φ(z). */ df: (z: number, a: number) => number; tex: string }> = {
  tanh: { f: Math.tanh, df: (_z, a) => 1 - a * a, tex: "\\tanh" },
  relu: { f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0), tex: "\\operatorname{ReLU}" },
  sigmoid: { f: sigmoid, df: (_z, a) => a * (1 - a), tex: "\\sigma" },
};

export const paramCount = (d: number, H: number) => d * H + H + H + 1;

/**
 * Seeded initialization: W₁ ~ N(0, (scale/√d)²), w₂ ~ N(0, (scale/√H)²), biases 0. scale = 1 keeps
 * the variance of each pre-activation near the variance of its inputs; scale = 0 gives the symmetric
 * all-zero start in which every hidden unit stays identical.
 */
export function initMLP(d: number, H: number, scale: number, seed: number): MLP {
  const rng = createRng(seed);
  return {
    W1: Array.from({ length: d }, () => Array.from({ length: H }, () => rng.normal(0, scale / Math.sqrt(d)))),
    b1: new Array<number>(H).fill(0),
    W2: Array.from({ length: H }, () => rng.normal(0, scale / Math.sqrt(H))),
    b2: 0,
  };
}

export interface Forward {
  Z1: number[][];
  A1: number[][];
  z: number[];
  p: number[];
}

export function forward(X: readonly (readonly number[])[], m: MLP, act: Activation): Forward {
  const H = m.b1.length;
  const phi = ACT[act].f;
  const Z1 = X.map((x) => Array.from({ length: H }, (_, j) => x.reduce((s, xi, i) => s + xi * m.W1[i][j], m.b1[j])));
  const A1 = Z1.map((r) => r.map(phi));
  const z = A1.map((a) => a.reduce((s, aj, j) => s + aj * m.W2[j], m.b2));
  return { Z1, A1, z, p: z.map(sigmoid) };
}

export const lossFromLogits = (z: readonly number[], y: readonly number[]) => z.reduce((s, zi, i) => s + softplus(zi) - y[i] * zi, 0) / z.length;

export function loss(X: readonly (readonly number[])[], y: readonly number[], m: MLP, act: Activation): number {
  return lossFromLogits(forward(X, m, act).z, y);
}

export interface Grads {
  W1: number[][];
  b1: number[];
  W2: number[];
  b2: number;
  /** δ = ∂L/∂z (n) and Δ = ∂L/∂Z₁ (n×H): the backward signals, for inspection. */
  dz: number[];
  dZ1: number[][];
}

export function backward(X: readonly (readonly number[])[], y: readonly number[], m: MLP, act: Activation, f: Forward = forward(X, m, act)): Grads {
  const n = X.length;
  const d = X[0].length;
  const H = m.b1.length;
  const dz = f.p.map((p, i) => (p - y[i]) / n);
  const W2 = Array.from({ length: H }, (_, j) => f.A1.reduce((s, a, i) => s + a[j] * dz[i], 0));
  const b2 = dz.reduce((s, v) => s + v, 0);
  const dZ1 = f.Z1.map((zr, i) => zr.map((zij, j) => dz[i] * m.W2[j] * ACT[act].df(zij, f.A1[i][j])));
  const W1 = Array.from({ length: d }, (_, a) => Array.from({ length: H }, (_, j) => X.reduce((s, x, i) => s + x[a] * dZ1[i][j], 0)));
  const b1 = Array.from({ length: H }, (_, j) => dZ1.reduce((s, r) => s + r[j], 0));
  return { W1, b1, W2, b2, dz, dZ1 };
}

export const step = (m: MLP, g: Grads, lr: number): MLP => ({
  W1: m.W1.map((r, i) => r.map((w, j) => w - lr * g.W1[i][j])),
  b1: m.b1.map((b, j) => b - lr * g.b1[j]),
  W2: m.W2.map((w, j) => w - lr * g.W2[j]),
  b2: m.b2 - lr * g.b2,
});

export const accuracy = (p: readonly number[], y: readonly number[]) => p.filter((pi, i) => (pi >= 0.5 ? 1 : 0) === y[i]).length / y.length;

/** Hidden ReLU units that are inactive (Z₁ ≤ 0) on every row: their gradient is 0, so they never recover. */
export const deadUnits = (Z1: number[][]) => (Z1[0] ?? []).map((_, j) => j).filter((j) => Z1.every((r) => r[j] <= 0));

export interface Snapshot {
  epoch: number;
  model: MLP;
  loss: number;
  trainAcc: number;
  testLoss: number | null;
  testAcc: number | null;
  dead: number;
  gradNorm: number;
}

/**
 * Full-batch gradient descent. Snapshots (at epoch 0, every `every` epochs and at the end) hold the
 * parameters θ_t and the quantities evaluated at θ_t, so a replay never shows interpolated states.
 */
export function train(
  train: { X: number[][]; y: number[] },
  opts: { H: number; act: Activation; lr: number; epochs: number; scale: number; seed: number; every?: number; test?: { X: number[][]; y: number[] } },
): Snapshot[] {
  const every = opts.every ?? Math.max(1, Math.round(opts.epochs / 100));
  let m = initMLP(train.X[0].length, opts.H, opts.scale, opts.seed);
  const out: Snapshot[] = [];
  for (let t = 0; t <= opts.epochs; t++) {
    const f = forward(train.X, m, opts.act);
    const g = backward(train.X, train.y, m, opts.act, f);
    if (t % every === 0 || t === opts.epochs) {
      const ft = opts.test ? forward(opts.test.X, m, opts.act) : null;
      const gn = Math.sqrt(g.W1.flat().reduce((s, v) => s + v * v, 0) + g.b1.reduce((s, v) => s + v * v, 0) + g.W2.reduce((s, v) => s + v * v, 0) + g.b2 ** 2);
      out.push({
        epoch: t,
        model: m,
        loss: lossFromLogits(f.z, train.y),
        trainAcc: accuracy(f.p, train.y),
        testLoss: ft && opts.test ? lossFromLogits(ft.z, opts.test.y) : null,
        testAcc: ft && opts.test ? accuracy(ft.p, opts.test.y) : null,
        dead: opts.act === "relu" ? deadUnits(f.Z1).length : 0,
        gradNorm: gn,
      });
    }
    if (t === opts.epochs) break;
    m = step(m, g, opts.lr);
    if (![m.b2, ...m.W2].every(Number.isFinite)) break;
  }
  return out;
}

/**
 * The model evaluated at the centres of an nx × ny grid over the box (row-major from the top-left).
 * A sampled picture of a nonlinear function: every cell is one exact evaluation, nothing is interpolated.
 */
export function evalGrid(m: MLP, act: Activation, box: { lo: [number, number]; hi: [number, number] }, nx: number, ny: number) {
  const pts: number[][] = [];
  for (let r = 0; r < ny; r++)
    for (let c = 0; c < nx; c++) pts.push([box.lo[0] + ((c + 0.5) * (box.hi[0] - box.lo[0])) / nx, box.hi[1] - ((r + 0.5) * (box.hi[1] - box.lo[1])) / ny]);
  return { pts, ...forward(pts, m, act) };
}

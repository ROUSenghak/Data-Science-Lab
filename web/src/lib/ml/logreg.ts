/**
 * Binary logistic regression, dimension-generic: p(y = 1 | x) = σ(wᵀx + b).
 *
 * Conventions (shared with the NumPy template logreg_numpy.py and the tests):
 * - loss  L(θ) = (1/n) Σ ℓ(zᵢ, yᵢ) + (λ/2)‖w‖²  with  ℓ(z, y) = softplus(z) − y·z,
 *   which equals −[y log σ(z) + (1 − y) log(1 − σ(z))] but never takes log(0);
 * - the intercept b is not penalized;
 * - gradient  ∇_w L = Xᵀ(p − y)/n + λw,  ∂L/∂b = mean(p − y);
 * - scikit-learn's C relates to λ by  λ = 1/(C·n)  (it minimizes C·Σℓ + ½‖w‖²).
 */

export interface ClassData {
  /** n rows of d features. */
  X: number[][];
  /** Labels in {0, 1}. */
  y: number[];
}

export interface LogReg {
  w: number[];
  b: number;
}

/** σ(z) = 1/(1 + e^−z), evaluated without overflow for either sign of z. */
export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/** Inverse of σ: the log-odds log(p / (1 − p)). */
export const logit = (p: number) => Math.log(p / (1 - p));

/** log(1 + e^z) without overflow. */
export const softplus = (z: number) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));

/** Cross-entropy of one sample from its logit z. */
export const bceLogit = (z: number, y: number) => softplus(z) - y * z;

export const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, v, i) => s + v * b[i], 0);

export const logits = (X: readonly (readonly number[])[], m: LogReg) => X.map((x) => dot(m.w, x) + m.b);
export const predictProba = (X: readonly (readonly number[])[], m: LogReg) => logits(X, m).map(sigmoid);

export const sqNorm = (w: readonly number[]) => dot(w, w);

export function loss(d: ClassData, m: LogReg, lambda = 0): number {
  const z = logits(d.X, m);
  return z.reduce((s, zi, i) => s + bceLogit(zi, d.y[i]), 0) / z.length + (lambda / 2) * sqNorm(m.w);
}

export function gradient(d: ClassData, m: LogReg, lambda = 0): { dw: number[]; db: number } {
  const n = d.X.length;
  const dw = m.w.map((wj) => lambda * wj);
  let db = 0;
  d.X.forEach((x, i) => {
    const r = sigmoid(dot(m.w, x) + m.b) - d.y[i];
    for (let j = 0; j < dw.length; j++) dw[j] += (r * x[j]) / n;
    db += r / n;
  });
  return { dw, db };
}

export interface LogRegStep {
  epoch: number;
  /** θ_t: the parameters this epoch's forward pass uses. */
  w: number[];
  b: number;
  /** L(θ_t). */
  loss: number;
  /** ∇L(θ_t). */
  dw: number[];
  db: number;
  /** θ_{t+1} = θ_t − η∇L(θ_t). */
  wNext: number[];
  bNext: number;
}

/** Full-batch gradient descent; loss and gradient of each step are evaluated at that step's θ_t. */
export function gradientDescent(d: ClassData, opts: { lr: number; epochs: number; w0?: number[]; b0?: number; lambda?: number }): LogRegStep[] {
  const dim = d.X[0]?.length ?? 0;
  const lambda = opts.lambda ?? 0;
  let w = opts.w0 ? [...opts.w0] : new Array<number>(dim).fill(0);
  let b = opts.b0 ?? 0;
  const steps: LogRegStep[] = [];
  for (let epoch = 0; epoch < opts.epochs; epoch++) {
    const m = { w, b };
    const g = gradient(d, m, lambda);
    const wNext = w.map((wj, j) => wj - opts.lr * g.dw[j]);
    const bNext = b - opts.lr * g.db;
    steps.push({ epoch, w, b, loss: loss(d, m, lambda), dw: g.dw, db: g.db, wNext, bNext });
    if (![...wNext, bNext].every(Number.isFinite)) break;
    w = wNext;
    b = bNext;
  }
  return steps;
}

/** Parameters after a run: the update of the last step (θ_T). */
export const finalModel = (steps: LogRegStep[]): LogReg => {
  const s = steps[steps.length - 1];
  return { w: s.wNext, b: s.bNext };
};

/**
 * Hessian of L in the parameter order (w₁ … w_d, b):
 * H = (1/n) Σ sᵢ x̃ᵢ x̃ᵢᵀ + λ·diag(1, …, 1, 0), with x̃ = (x, 1) and sᵢ = pᵢ(1 − pᵢ).
 */
export function hessian(d: ClassData, m: LogReg, lambda = 0): number[][] {
  const k = m.w.length + 1;
  const H = Array.from({ length: k }, (_, r) => Array.from({ length: k }, (_, c) => (r === c && r < k - 1 ? lambda : 0)));
  const n = d.X.length;
  d.X.forEach((x) => {
    const p = sigmoid(dot(m.w, x) + m.b);
    const s = (p * (1 - p)) / n;
    const xt = [...x, 1];
    for (let r = 0; r < k; r++) for (let c = 0; c < k; c++) H[r][c] += s * xt[r] * xt[c];
  });
  return H;
}

/** Solve A v = rhs by Gaussian elimination with partial pivoting; null if A is (numerically) singular. */
export function solve(A: number[][], rhs: number[]): number[] | null {
  const k = rhs.length;
  const M = A.map((row, i) => [...row, rhs[i]]);
  for (let c = 0; c < k; c++) {
    let piv = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    if (Math.abs(M[piv][c]) < 1e-300) return null;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = c + 1; r < k; r++) {
      const f = M[r][c] / M[c][c];
      for (let j = c; j <= k; j++) M[r][j] -= f * M[c][j];
    }
  }
  const v = new Array<number>(k).fill(0);
  for (let r = k - 1; r >= 0; r--) {
    let s = M[r][k];
    for (let j = r + 1; j < k; j++) s -= M[r][j] * v[j];
    v[r] = s / M[r][r];
  }
  return v;
}

export interface NewtonResult {
  model: LogReg;
  iterations: number;
  converged: boolean;
  /** L(θ_k) for k = 0 … iterations. */
  losses: number[];
  gradNorm: number;
}

/**
 * Newton's method (iteratively reweighted least squares) with backtracking, from θ = 0.
 * Used as the reference optimum: with λ > 0 the loss is strictly convex and Newton converges
 * quadratically. `converged` means ‖∇L‖ < tol. With λ = 0 on separable data there is no minimizer: the
 * iterates grow until the gradient underflows below tol, so check the loss along θ → cθ, not this flag.
 */
export function newton(d: ClassData, opts: { lambda?: number; tol?: number; maxIter?: number } = {}): NewtonResult {
  const lambda = opts.lambda ?? 0;
  const tol = opts.tol ?? 1e-10;
  const maxIter = opts.maxIter ?? 100;
  let m: LogReg = { w: new Array<number>(d.X[0]?.length ?? 0).fill(0), b: 0 };
  let L = loss(d, m, lambda);
  const losses = [L];
  let gNorm = Infinity;
  for (let it = 0; it < maxIter; it++) {
    const g = gradient(d, m, lambda);
    const gv = [...g.dw, g.db];
    gNorm = Math.sqrt(sqNorm(gv));
    if (gNorm < tol) return { model: m, iterations: it, converged: true, losses, gradNorm: gNorm };
    const step = solve(hessian(d, m, lambda), gv);
    if (!step) break;
    let t = 1;
    let next: LogReg = m;
    let Ln = L;
    // Armijo backtracking: accept the first t with sufficient decrease. Once the gradient is small,
    // Newton is in its quadratic regime and the loss change is at the level of its own rounding
    // error, so the full step is taken without a line search.
    for (let k = 0; k < 50; k++) {
      next = { w: m.w.map((wj, j) => wj - t * step[j]), b: m.b - t * step[step.length - 1] };
      Ln = loss(d, next, lambda);
      if (gNorm < 1e-6 || Ln <= L - 1e-4 * t * dot(gv, step)) break;
      t /= 2;
    }
    if (gNorm >= 1e-6 && Ln > L) break; // line search failed far from the optimum
    m = next;
    L = Ln;
    losses.push(L);
  }
  const g = gradient(d, m, lambda);
  gNorm = Math.sqrt(sqNorm([...g.dw, g.db]));
  return { model: m, iterations: losses.length - 1, converged: gNorm < tol, losses, gradNorm: gNorm };
}

/** λ that matches scikit-learn's LogisticRegression(C) on n training rows. */
export const lambdaFromC = (C: number, n: number) => 1 / (C * n);

/* ------------------------------------------------------------------ geometry of a 2-D model */

export type Pt = [number, number];
export interface Box {
  lo: Pt;
  hi: Pt;
}

/** Keep the part of a convex polygon where a·p ≤ c (Sutherland–Hodgman, one edge). */
export function clipHalfPlane(poly: Pt[], a: Pt, c: number): Pt[] {
  const inside = (p: Pt) => a[0] * p[0] + a[1] * p[1] <= c;
  const out: Pt[] = [];
  for (let m = 0; m < poly.length; m++) {
    const p = poly[m];
    const q = poly[(m + 1) % poly.length];
    const pin = inside(p);
    if (pin) out.push(p);
    if (pin !== inside(q)) {
      const t = (c - a[0] * p[0] - a[1] * p[1]) / (a[0] * (q[0] - p[0]) + a[1] * (q[1] - p[1]));
      out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
    }
  }
  return out;
}

const boxPolygon = (box: Box): Pt[] => [
  [box.lo[0], box.lo[1]],
  [box.hi[0], box.lo[1]],
  [box.hi[0], box.hi[1]],
  [box.lo[0], box.hi[1]],
];

/**
 * Exact regions of the box where the predicted probability lies between consecutive `levels`
 * (increasing, inside (0, 1)). Because z = wᵀx + b is linear, each region is the strip between two
 * parallel lines z = logit(level): no sampling or interpolation. Band k covers [levels[k−1], levels[k]],
 * with 0 and 1 added at the ends.
 */
export function probabilityBands(m: LogReg, levels: number[], box: Box): { lo: number; hi: number; poly: Pt[] }[] {
  const edges = [0, ...levels, 1];
  if (m.w[0] === 0 && m.w[1] === 0) {
    // Constant probability σ(b): exactly one band (half-open [lo, hi)) covers the whole box.
    const p = sigmoid(m.b);
    const k = Math.max(0, edges.findIndex((e, j) => j + 1 < edges.length && p >= e && p < edges[j + 1]));
    return [{ lo: edges[k], hi: edges[k + 1], poly: boxPolygon(box) }];
  }
  const a: Pt = [m.w[0], m.w[1]];
  const out: { lo: number; hi: number; poly: Pt[] }[] = [];
  for (let k = 0; k + 1 < edges.length; k++) {
    let poly = boxPolygon(box);
    const lo = edges[k];
    const hi = edges[k + 1];
    // z ≥ logit(lo)  ⇔  −a·x ≤ b − logit(lo);   z ≤ logit(hi)  ⇔  a·x ≤ logit(hi) − b
    if (lo > 0) poly = clipHalfPlane(poly, [-a[0], -a[1]], m.b - logit(lo));
    if (hi < 1 && poly.length) poly = clipHalfPlane(poly, a, logit(hi) - m.b);
    if (poly.length >= 3) out.push({ lo, hi, poly });
  }
  return out;
}

/** Segment of the line wᵀx + b = z₀ inside the box, or null if it misses the box (or w = 0). */
export function levelLine(m: LogReg, z0: number, box: Box): [Pt, Pt] | null {
  const [w1, w2] = m.w;
  const c = z0 - m.b;
  const hits: Pt[] = [];
  const add = (p: Pt) => {
    if (p.every(Number.isFinite) && !hits.some((h) => Math.abs(h[0] - p[0]) + Math.abs(h[1] - p[1]) < 1e-12)) hits.push(p);
  };
  if (w2 !== 0)
    for (const x of [box.lo[0], box.hi[0]]) {
      const y = (c - w1 * x) / w2;
      if (y >= box.lo[1] && y <= box.hi[1]) add([x, y]);
    }
  if (w1 !== 0)
    for (const y of [box.lo[1], box.hi[1]]) {
      const x = (c - w2 * y) / w1;
      if (x >= box.lo[0] && x <= box.hi[0]) add([x, y]);
    }
  return hits.length >= 2 ? [hits[0], hits[1]] : null;
}

/**
 * Logistic regression in the browser against independent references: a NumPy trajectory
 * (logreg_numpy.py), finite differences, Newton's optimality conditions, exact geometry, and the
 * failure cases the lesson states (separable data, XOR).
 */
import { describe, expect, it } from "vitest";
import fixture from "./__fixtures__/logreg-numpy.json";
import { gaussianBayes, generateGaussian, generateSeparable, generateXor, SEPARABLE_NORMAL, withProduct } from "./classification";
import { polygonArea } from "./kmeans";
import {
  bceLogit,
  finalModel,
  gradient,
  gradientDescent,
  hessian,
  levelLine,
  logit,
  loss,
  newton,
  predictProba,
  probabilityBands,
  sigmoid,
  softplus,
  type ClassData,
  type LogReg,
} from "./logreg";

describe("numerically stable primitives", () => {
  it("sigmoid is finite, monotone and symmetric at extreme logits", () => {
    expect(sigmoid(0)).toBe(0.5);
    expect(sigmoid(-1000)).toBe(0);
    expect(sigmoid(1000)).toBe(1);
    for (const z of [-30, -3, -0.1, 0.1, 3, 30]) expect(sigmoid(z) + sigmoid(-z)).toBeCloseTo(1, 15);
    expect(logit(sigmoid(2.5))).toBeCloseTo(2.5, 12);
  });

  it("cross-entropy from logits stays finite where log σ(z) underflows", () => {
    // y = 1, z = −800: σ(z) = 0 in float64, so −log σ(z) would be ∞; the exact value is ≈ 800.
    expect(bceLogit(-800, 1)).toBeCloseTo(800, 9);
    expect(bceLogit(800, 0)).toBeCloseTo(800, 9);
    expect(bceLogit(0, 1)).toBeCloseTo(Math.LN2, 15);
    expect(softplus(-800)).toBe(0);
    // agrees with the textbook formula where that one is accurate
    for (const [z, y] of [[0.7, 1], [-1.3, 0], [2, 0]]) expect(bceLogit(z, y)).toBeCloseTo(-(y * Math.log(sigmoid(z)) + (1 - y) * Math.log(1 - sigmoid(z))), 13);
  });
});

describe("gradient descent reproduces the NumPy run", () => {
  const d: ClassData = { X: fixture.X, y: fixture.y };
  const { learning_rate: lr, epochs, l2 } = fixture.params;
  const steps = gradientDescent(d, { lr, epochs, lambda: l2 });

  it("same loss, gradient and parameters at every epoch (float64, 1e-12)", () => {
    expect(steps).toHaveLength(fixture.steps.length);
    fixture.steps.forEach((ref, t) => {
      const s = steps[t];
      expect(Math.abs(s.loss - ref.loss)).toBeLessThan(1e-12);
      s.dw.forEach((v, j) => expect(Math.abs(v - ref.dw[j])).toBeLessThan(1e-12));
      expect(Math.abs(s.db - ref.db)).toBeLessThan(1e-12);
      s.wNext.forEach((v, j) => expect(Math.abs(v - ref.w[j])).toBeLessThan(1e-12));
      expect(Math.abs(s.bNext - ref.b)).toBeLessThan(1e-12);
    });
  });

  it("the analytic gradient matches central finite differences", () => {
    const m: LogReg = { w: [0.8, -0.4], b: 0.3 };
    const g = gradient(d, m, l2);
    const h = 1e-6;
    const fd = (f: (e: number) => LogReg) => (loss(d, f(h), l2) - loss(d, f(-h), l2)) / (2 * h);
    expect(g.dw[0]).toBeCloseTo(fd((e) => ({ w: [0.8 + e, -0.4], b: 0.3 })), 8);
    expect(g.dw[1]).toBeCloseTo(fd((e) => ({ w: [0.8, -0.4 + e], b: 0.3 })), 8);
    expect(g.db).toBeCloseTo(fd((e) => ({ w: [0.8, -0.4], b: 0.3 + e })), 8);
  });
});

describe("Newton's method gives the optimum", () => {
  const d = generateGaussian({ n: 200, separation: 2, positiveFraction: 0.5, seed: 1 });

  it("converges quadratically to a zero gradient; GD approaches the same point", () => {
    const r = newton(d, { lambda: 0.01 });
    expect(r.converged).toBe(true);
    expect(r.iterations).toBeLessThan(10);
    const gd = finalModel(gradientDescent(d, { lr: 2, epochs: 3000, lambda: 0.01 }));
    gd.w.forEach((v, j) => expect(v).toBeCloseTo(r.model.w[j], 8));
    expect(gd.b).toBeCloseTo(r.model.b, 8);
  });

  it("the Hessian matches finite differences of the gradient (convexity: positive definite)", () => {
    const m: LogReg = { w: [0.5, 1], b: -0.2 };
    const H = hessian(d, m, 0.01);
    const h = 1e-6;
    const g = (mm: LogReg) => {
      const r = gradient(d, mm, 0.01);
      return [...r.dw, r.db];
    };
    const shift = (k: number, e: number): LogReg => ({ w: m.w.map((v, j) => (j === k ? v + e : v)), b: k === 2 ? m.b + e : m.b });
    for (let k = 0; k < 3; k++) {
      const col = g(shift(k, h)).map((v, r) => (v - g(shift(k, -h))[r]) / (2 * h));
      col.forEach((v, r) => expect(H[r][k]).toBeCloseTo(v, 7));
    }
    expect(H[0][0] > 0 && H[0][0] * H[1][1] - H[0][1] * H[1][0] > 0).toBe(true);
  });

  it("on large samples the fit approaches the Bayes-optimal (true) model of the Gaussian classes", () => {
    const cfg = { n: 20000, separation: 2, positiveFraction: 0.3, seed: 5 };
    const fit = newton(generateGaussian(cfg)).model;
    const truth = gaussianBayes(cfg);
    fit.w.forEach((v, j) => expect(Math.abs(v - truth.w[j])).toBeLessThan(0.06));
    expect(Math.abs(fit.b - truth.b)).toBeLessThan(0.06);
  });
});

describe("failure cases stated in the lesson", () => {
  it("separable data: without a penalty ‖w‖ grows without bound, with L2 it converges", () => {
    const d = generateSeparable(80, 0.4, 2);
    d.X.forEach((x, i) => expect(SEPARABLE_NORMAL[0] * x[0] + SEPARABLE_NORMAL[1] * x[1] > 0).toBe(d.y[i] === 1));
    const norms = (lambda: number) => {
      const steps = gradientDescent(d, { lr: 1, epochs: 4000, lambda });
      return [100, 1000, 3999].map((t) => Math.hypot(...steps[t].wNext));
    };
    const [a, b, c] = norms(0);
    expect(b > a && c > b + 1).toBe(true); // keeps growing (logarithmically)
    // No minimizer: scaling any separating θ up lowers the loss further, so Newton's iterates run off.
    const unreg = newton(d, { maxIter: 60 }).model;
    expect(Math.hypot(...unreg.w)).toBeGreaterThan(20);
    expect(loss(d, { w: unreg.w.map((v) => 2 * v), b: 2 * unreg.b })).toBeLessThan(loss(d, unreg));
    const [ra, , rc] = norms(0.01);
    expect(Math.abs(rc - ra)).toBeLessThan(0.05 * rc);
    expect(newton(d, { lambda: 0.01 }).converged).toBe(true);
  });

  it("XOR: the best line is no better than chance; adding x₁x₂ makes it separable", () => {
    const d = generateXor(200, 0.5, 3);
    const acc = (dd: ClassData, m: LogReg) => predictProba(dd.X, m).filter((p, i) => (p >= 0.5 ? 1 : 0) === dd.y[i]).length / dd.y.length;
    const lin = newton(d, { lambda: 1e-3 }).model;
    expect(acc(d, lin)).toBeLessThan(0.62);
    const dp = withProduct(d);
    expect(acc(dp, newton(dp, { lambda: 1e-3 }).model)).toBeGreaterThan(0.97);
  });

  it("imbalance: generator gives the exact class counts", () => {
    const d = generateGaussian({ n: 300, separation: 1, positiveFraction: 0.05, seed: 0 });
    expect(d.y.filter((v) => v === 1).length).toBe(15);
  });
});

describe("decision-boundary geometry is exact", () => {
  const m: LogReg = { w: [1.3, -0.7], b: 0.4 };
  const box = { lo: [-3, -2] as [number, number], hi: [4, 5] as [number, number] };
  const levels = [0.1, 0.3, 0.5, 0.7, 0.9];

  it("probability bands tile the box and contain exactly their probabilities", () => {
    const bands = probabilityBands(m, levels, box);
    expect(bands.reduce((s, b) => s + polygonArea(b.poly), 0)).toBeCloseTo(7 * 7, 9);
    for (const band of bands) {
      const c = band.poly.reduce((a, p) => [a[0] + p[0] / band.poly.length, a[1] + p[1] / band.poly.length], [0, 0]);
      const p = sigmoid(m.w[0] * c[0] + m.w[1] * c[1] + m.b);
      expect(p >= band.lo - 1e-12 && p <= band.hi + 1e-12).toBe(true);
    }
  });

  it("the p = 0.5 line has z = 0 at both ends; w = 0 gives one band and no line", () => {
    const seg = levelLine(m, 0, box)!;
    for (const q of seg) expect(m.w[0] * q[0] + m.w[1] * q[1] + m.b).toBeCloseTo(0, 12);
    const flat = { w: [0, 0], b: 1 };
    expect(levelLine(flat, 0, box)).toBeNull();
    const bands = probabilityBands(flat, levels, box);
    expect(bands).toHaveLength(1);
    expect(bands[0].lo).toBe(0.7); // σ(1) ≈ 0.73
    // at initialization (w = 0, b = 0) every p is exactly ½: one band, not two overlapping ones
    expect(probabilityBands({ w: [0, 0], b: 0 }, levels, box)).toHaveLength(1);
  });
});

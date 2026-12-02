/** Degenerate and boundary inputs of the linear-regression maths (linreg.ts, gdTimeline.ts). */
import { describe, expect, it } from "vitest";
import { regimeOf } from "./gdTimeline";
import { gradient, gradientDescent, leastSquares, lossEllipse, mse, stability } from "./linreg";

describe("constant feature (Var(x) = 0): singular normal equations", () => {
  const d = { x: [2, 2, 2, 2], y: [1, 3, 4, 8] };

  it("returns the minimum-norm least-squares solution, flagged as not unique", () => {
    const ls = leastSquares(d);
    expect(ls.unique).toBe(false);
    // every minimizer satisfies w·x̄ + b = ȳ; the minimum-norm one is ȳ(x̄, 1)/(x̄² + 1)
    expect(2 * ls.w + ls.b).toBeCloseTo(4, 12);
    expect(ls.w).toBeCloseTo(8 / 5, 12);
    expect(ls.b).toBeCloseTo(4 / 5, 12);
    // the minimum loss is the variance of y
    expect(ls.loss).toBeCloseTo((9 + 1 + 0 + 16) / 4, 12);
    const g = gradient(ls.w, ls.b, d);
    expect(Math.abs(g.dw) + Math.abs(g.db)).toBeLessThan(1e-12);
  });

  it("reports λ_min = 0 and an infinite condition number", () => {
    const s = stability(d);
    expect(s.lambdaMin).toBe(0);
    expect(s.condition).toBe(Infinity);
    expect(s.lambdaMax).toBeCloseTo(2 * (4 + 1), 12); // trace of H = 2[[4, 2], [2, 1]]
  });

  it("has no elliptical level sets", () => {
    expect(lossEllipse(d, 10)).toEqual([]);
  });

  it("gradient descent below 2/λ_max still converges, to a minimizer (not necessarily the minimum-norm one)", () => {
    const s = stability(d);
    const steps = gradientDescent(d, { lr: 0.9 * s.criticalLR, epochs: 400, w0: 3, b0: -1 });
    const last = steps[steps.length - 1];
    expect(mse(last.wNext, last.bNext, d)).toBeCloseTo(leastSquares(d).loss, 9);
  });

  it("all-zero feature: H = diag(0, 2), the minimizer is b = ȳ", () => {
    const z = { x: [0, 0, 0], y: [1, 2, 6] };
    const ls = leastSquares(z);
    expect(ls).toMatchObject({ w: 0, b: 3, unique: false });
    expect(stability(z).criticalLR).toBeCloseTo(1, 12);
  });
});

describe("learning-rate boundary η = 2/λ_max", () => {
  const d = { x: [0, 1, 2, 3, 4], y: [1, 2.9, 5.2, 7.1, 8.8] };
  const s = stability(d);

  it("is classified as non-convergent, and just below it as convergent", () => {
    expect(regimeOf(s.criticalLR, s.lambdaMax)).toBe("diverge");
    expect(regimeOf(s.criticalLR * (1 - 1e-6), s.lambdaMax)).toBe("zigzag");
    expect(regimeOf(1 / s.lambdaMax, s.lambdaMax)).toBe("monotone");
  });

  it("at the boundary the steep error component keeps its size: the loss neither converges nor explodes", () => {
    const steps = gradientDescent(d, { lr: s.criticalLR, epochs: 2000, w0: 0, b0: 0 });
    const excess = steps.map((st) => st.loss - leastSquares(d).loss);
    const tail = excess.slice(-100);
    expect(Math.min(...tail)).toBeGreaterThan(1e-3); // does not converge
    expect(Math.max(...tail)).toBeLessThan(excess[0] * 10); // does not blow up
  });

  it("far above it, the run stops at the first non-finite parameter instead of producing NaN frames", () => {
    const steps = gradientDescent(d, { lr: 50 * s.criticalLR, epochs: 5000, w0: 0, b0: 0 });
    expect(steps.length).toBeLessThan(5000);
    for (const st of steps) {
      expect(Number.isFinite(st.w) && Number.isFinite(st.b)).toBe(true);
    }
  });
});

describe("centering", () => {
  it("never increases the condition number, and leaves the fitted line unchanged (random datasets)", async () => {
    const { centerX, generateDataset } = await import("./linreg");
    for (let seed = 0; seed < 200; seed++) {
      const shift = (seed % 13) - 6;
      const d0 = generateDataset({ n: 5 + (seed % 40), noise: 1, seed, xMin: shift, xMax: shift + 0.2 + (seed % 7) });
      const c = centerX(d0);
      expect(stability(c).condition).toBeLessThanOrEqual(stability(d0).condition * (1 + 1e-9));
      const a = leastSquares(d0);
      const b = leastSquares(c);
      const xbar = d0.x.reduce((s, v) => s + v, 0) / d0.x.length;
      expect(b.w).toBeCloseTo(a.w, 8);
      expect(b.b).toBeCloseTo(a.b + a.w * xbar, 8); // intercept = prediction at x̄
    }
  });
});

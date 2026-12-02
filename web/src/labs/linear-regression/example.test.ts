import { describe, expect, it } from "vitest";
import { exampleStep } from "./example";

describe("lesson example: one gradient step by hand", () => {
  const s = exampleStep();
  it("matches the hand computation in exact fractions", () => {
    expect(s.r).toEqual([-1, -2, -6]);
    expect(s.L0).toBeCloseTo(41 / 3, 14);
    expect(s.dw).toBeCloseTo(-28 / 3, 14); // (2/3)(0·(−1) + 1·(−2) + 2·(−6))
    expect(s.db).toBeCloseTo(-6, 14); // (2/3)(−9)
    expect(s.w1).toBeCloseTo(14 / 15, 14);
    expect(s.b1).toBeCloseTo(0.6, 14);
    expect(s.L1).toBeLessThan(s.L0);
  });
  it("has least-squares solution w* = 5/2, b* = 1/2, L* = 1/2", () => {
    expect(s.opt.w).toBeCloseTo(2.5, 14);
    expect(s.opt.b).toBeCloseTo(0.5, 14);
    expect(s.opt.loss).toBeCloseTo(0.5, 14);
  });
  it("uses a stable learning rate: η = 0.1 < 2/λ_max", () => {
    // H = 2[[5/3, 1], [1, 1]]: λ = (16/3 ± √(160/9))/2
    const lmax = (16 / 3 + Math.sqrt(160 / 9)) / 2;
    expect(s.stab.lambdaMax).toBeCloseTo(lmax, 12);
    expect(0.1).toBeLessThan(s.stab.criticalLR);
  });
});

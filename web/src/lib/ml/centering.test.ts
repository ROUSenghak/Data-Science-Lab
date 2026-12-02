import { describe, expect, it } from "vitest";
import { diabetesBMI } from "@/lib/data/real";
import { centeringExperiment, excessLoss } from "./centering";
import { generateDataset, leastSquares, mse } from "./linreg";

describe("excess loss as a quadratic form", () => {
  it("equals L(θ) − L* away from the minimum", () => {
    const d = generateDataset({ n: 30, noise: 1, seed: 7 });
    const opt = leastSquares(d);
    for (const [w, b] of [[0, 0], [3, -1], [opt.w + 0.01, opt.b - 0.02]]) {
      expect(excessLoss(d, w, b)).toBeCloseTo(mse(w, b, d) - opt.loss, 9);
    }
  });
});

describe("centering experiment on the diabetes data", () => {
  const [raw, cen] = centeringExperiment(diabetesBMI().data, 300);
  it("starts both runs from the same line, hence the same loss", () => {
    expect(raw.relExcess[0]).toBeCloseTo(cen.relExcess[0], 9);
  });
  it("centered reaches 1e-6 relative excess quickly; raw does not within 300 epochs", () => {
    expect(cen.condition).toBeLessThan(25);
    expect(raw.condition).toBeGreaterThan(1e4);
    expect(cen.epochsToTol).not.toBeNull();
    expect(cen.epochsToTol!).toBeLessThan(200);
    expect(raw.epochsToTol).toBeNull();
  });
  it("never increases the excess loss in the centered run (η ≤ 2/λ_max, monotone in the H-norm)", () => {
    for (let t = 1; t < cen.relExcess.length; t++) expect(cen.relExcess[t]).toBeLessThanOrEqual(cen.relExcess[t - 1] * (1 + 1e-12));
  });
});

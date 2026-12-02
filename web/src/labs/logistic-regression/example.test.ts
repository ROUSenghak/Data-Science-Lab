/** The lesson's hand-worked step, checked in exact arithmetic: at θ₀ = 0 every p is ½. */
import { describe, expect, it } from "vitest";
import { exampleStep } from "./example";

describe("one gradient step by hand", () => {
  it("L(θ₀) = log 2, ∇L = (−1/2, −1/6), θ₁ = (1/2, 1/6), and the loss falls", () => {
    const s = exampleStep();
    expect(s.L0).toBeCloseTo(Math.LN2, 15);
    expect(s.dw).toBeCloseTo(-1 / 2, 15); // (1/3)[(½)(−1) + (−½)(0) + (−½)(2)]
    expect(s.db).toBeCloseTo(-1 / 6, 15); // (1/3)(½ − ½ − ½)
    expect(s.w1).toBeCloseTo(1 / 2, 15);
    expect(s.b1).toBeCloseTo(1 / 6, 15);
    // L(θ₁) = (1/3)[log(1 + e^{z₁}) + log(1 + e^{−z₂}) + log(1 + e^{−z₃})], z = (−1/3, 1/6, 7/6)
    const exact = (Math.log1p(Math.exp(-1 / 3)) + Math.log1p(Math.exp(-1 / 6)) + Math.log1p(Math.exp(-7 / 6))) / 3;
    expect(s.L1).toBeCloseTo(exact, 15);
    expect(s.L1).toBeLessThan(s.L0);
  });
});

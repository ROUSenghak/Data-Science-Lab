/**
 * Controlled experiment: gradient descent on the raw feature vs the centered feature.
 * Same data, same starting line ŷ = 0 (θ₀ = 0 in both parameterizations), each variant with its own best fixed step
 * η = 2/(λ_min + λ_max), so the comparison isolates the effect of the geometry (κ).
 */
import { centerX, gradientDescent, hessian, leastSquares, stability, type Dataset } from "./linreg";

/**
 * L(θ) − L* computed as ½ (θ − θ*)ᵀ H (θ − θ*), which is exact for a quadratic and, unlike the
 * difference of two nearly equal losses, does not lose precision near the minimum.
 */
export function excessLoss(d: Dataset, w: number, b: number, opt = leastSquares(d)): number {
  const H = hessian(d);
  const e0 = w - opt.w;
  const e1 = b - opt.b;
  return 0.5 * (H[0][0] * e0 * e0 + 2 * H[0][1] * e0 * e1 + H[1][1] * e1 * e1);
}

export interface CenteringRun {
  label: "raw" | "centered";
  lr: number;
  condition: number;
  /** Rate (κ − 1)/(κ + 1): the factor by which the slow error component shrinks per epoch. */
  rate: number;
  /** (L(θ_t) − L*) / L* for t = 0 … epochs. */
  relExcess: number[];
  /** First epoch with relative excess ≤ tol, or null if not reached. */
  epochsToTol: number | null;
}

export function centeringExperiment(d: Dataset, epochs: number, tol = 1e-6): CenteringRun[] {
  return (["raw", "centered"] as const).map((label) => {
    const dv = label === "raw" ? d : centerX(d);
    const s = stability(dv);
    const lr = 2 / (s.lambdaMin + s.lambdaMax);
    const opt = leastSquares(dv);
    const steps = gradientDescent(dv, { lr, epochs, w0: 0, b0: 0 });
    const thetas = [...steps.map((st) => [st.w, st.b] as const), [steps[steps.length - 1].wNext, steps[steps.length - 1].bNext] as const];
    const relExcess = thetas.map(([w, b]) => excessLoss(dv, w, b, opt) / opt.loss);
    const k = relExcess.findIndex((v) => v <= tol);
    return { label, lr, condition: s.condition, rate: (s.condition - 1) / (s.condition + 1), relExcess, epochsToTol: k < 0 ? null : k };
  });
}

/**
 * The lesson's hand-worked example: three points, one gradient step. Every number shown in the
 * lesson is computed here by linreg.ts; example.test.ts checks them against exact fractions, so
 * the text, the formulas and the implementation cannot disagree.
 */
import { gradient, leastSquares, mse, predict, stability, type Dataset } from "@/lib/ml/linreg";

/** The lesson's dataset (n = 30, σ = 1, seed 7); the playground starts with the same one. */
export const LESSON_DATA = { n: 30, noise: 1, seed: 7 } as const;

export const EXAMPLE: Dataset = { x: [0, 1, 2], y: [1, 2, 6] };
export const EXAMPLE_LR = 0.1;

export function exampleStep() {
  const d = EXAMPLE;
  const w0 = 0;
  const b0 = 0;
  const yHat = predict(w0, b0, d.x);
  const r = yHat.map((v, i) => v - d.y[i]);
  const L0 = mse(w0, b0, d);
  const { dw, db } = gradient(w0, b0, d);
  const w1 = w0 - EXAMPLE_LR * dw;
  const b1 = b0 - EXAMPLE_LR * db;
  return { d, w0, b0, yHat, r, L0, dw, db, w1, b1, L1: mse(w1, b1, d), opt: leastSquares(d), stab: stability(d) };
}

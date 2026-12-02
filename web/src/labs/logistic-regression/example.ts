import { gradient, loss } from "@/lib/ml/logreg";

/** The lesson's hand-worked step: three points on one feature, θ₀ = 0, η = 1. */
export const EXAMPLE = { x: [-1, 0, 2], y: [0, 1, 1], lr: 1 };

export function exampleStep() {
  const d = { X: EXAMPLE.x.map((v) => [v]), y: EXAMPLE.y };
  const m0 = { w: [0], b: 0 };
  const g = gradient(d, m0);
  const m1 = { w: [-EXAMPLE.lr * g.dw[0]], b: -EXAMPLE.lr * g.db };
  return { L0: loss(d, m0), dw: g.dw[0], db: g.db, w1: m1.w[0], b1: m1.b, L1: loss(d, m1) };
}

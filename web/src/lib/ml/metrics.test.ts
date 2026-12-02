/** Classification metrics against brute-force definitions. */
import { describe, expect, it } from "vitest";
import { mulberry32 } from "./random";
import { auc, brier, calibration, confusion, logLossFromLogits, rates, rocCurve } from "./metrics";

/** P(score of a random positive > score of a random negative) + ½ P(tie): the probabilistic meaning of AUC. */
function aucBruteForce(y: number[], s: number[]) {
  let num = 0;
  let den = 0;
  y.forEach((yi, i) =>
    y.forEach((yj, j) => {
      if (yi !== 1 || yj !== 0) return;
      den++;
      num += s[i] > s[j] ? 1 : s[i] === s[j] ? 0.5 : 0;
    }),
  );
  return num / den;
}

const random = (n: number, seed: number, ties = false) => {
  const r = mulberry32(seed);
  const y = Array.from({ length: n }, () => (r() < 0.35 ? 1 : 0));
  const s = y.map((v) => {
    const x = 0.6 * v + r();
    return ties ? Math.round(x * 5) / 5 : x;
  });
  return { y, s };
};

describe("ROC and AUC", () => {
  it.each([1, 2, 3])("AUC equals the pairwise-ranking probability (seed %i, with and without ties)", (seed) => {
    for (const ties of [false, true]) {
      const { y, s } = random(120, seed, ties);
      expect(auc(rocCurve(y, s))).toBeCloseTo(aucBruteForce(y, s), 12);
    }
  });

  it("the curve runs from (0, 0) to (1, 1), never decreases, and each point is the confusion at its threshold", () => {
    const { y, s } = random(80, 9, true);
    const roc = rocCurve(y, s);
    expect(roc[0]).toMatchObject({ fpr: 0, tpr: 0 });
    expect(roc.at(-1)).toMatchObject({ fpr: 1, tpr: 1 });
    for (let k = 1; k < roc.length; k++) {
      expect(roc[k].fpr >= roc[k - 1].fpr && roc[k].tpr >= roc[k - 1].tpr).toBe(true);
      const r = rates(confusion(y, s, roc[k].threshold));
      expect(r.recall).toBeCloseTo(roc[k].tpr, 14);
      expect(r.fpr).toBeCloseTo(roc[k].fpr, 14);
    }
  });

  it("perfect ranking gives 1, reversed gives 0, constant scores give ½", () => {
    const y = [0, 0, 1, 1];
    expect(auc(rocCurve(y, [0.1, 0.2, 0.8, 0.9]))).toBe(1);
    expect(auc(rocCurve(y, [0.9, 0.8, 0.2, 0.1]))).toBe(0);
    expect(auc(rocCurve(y, [0.5, 0.5, 0.5, 0.5]))).toBe(0.5);
  });
});

describe("threshold metrics", () => {
  it("counts partition the data; undefined ratios are null", () => {
    const { y, s } = random(50, 4);
    for (const t of [0, 0.3, 0.9, 2]) {
      const c = confusion(y, s, t);
      expect(c.tp + c.fp + c.tn + c.fn).toBe(50);
    }
    const none = rates(confusion(y, s, 2)); // nothing predicted positive
    expect(none.precision).toBeNull();
    expect(none.recall).toBe(0);
    expect(none.balancedAccuracy).toBe(0.5);
  });

  it("the accuracy paradox: predicting all negative scores the negative fraction", () => {
    const y = [...Array(95).fill(0), ...Array(5).fill(1)];
    const r = rates(confusion(y, y.map(() => 0), 0.5));
    expect(r.accuracy).toBe(0.95);
    expect(r.recall).toBe(0);
    expect(r.balancedAccuracy).toBe(0.5);
  });
});

describe("calibration and proper scores", () => {
  it("bins count every prediction once; their weighted means reproduce the overall means", () => {
    const { y, s } = random(200, 5);
    const p = s.map((v) => v / 1.6);
    const bins = calibration(y, p, 10);
    expect(bins.reduce((a, b) => a + b.count, 0)).toBe(200);
    const meanP = bins.reduce((a, b) => a + b.meanP * b.count, 0) / 200;
    expect(meanP).toBeCloseTo(p.reduce((a, v) => a + v, 0) / 200, 12);
    for (const b of bins) expect(b.meanP > b.lo - 1e-12 && b.meanP <= b.hi + 1e-12).toBe(true);
  });

  it("Brier score and log loss: perfect = 0, coin flip = ¼ and log 2", () => {
    expect(brier([0, 1], [0, 1])).toBe(0);
    expect(brier([0, 1], [0.5, 0.5])).toBe(0.25);
    expect(logLossFromLogits([0, 1], [0, 0])).toBeCloseTo(Math.LN2, 15);
  });
});

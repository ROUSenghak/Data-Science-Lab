/** Train/test split and scaling: deterministic, stratified, disjoint, and free of test-set leakage. */
import { describe, expect, it } from "vitest";
import { fitScaler, prepareSplit, standardize, stratifiedSplit } from "./split";

const labels = (nPos: number, n: number) => Array.from({ length: n }, (_, i) => (i % Math.round(n / nPos) === 0 && i / Math.round(n / nPos) < nPos ? 1 : 0));

describe("stratifiedSplit", () => {
  const y = labels(30, 200);

  it("partitions the indices: disjoint, complete, sorted", () => {
    const { train, test } = stratifiedSplit(y, 0.25, 7);
    const all = [...train, ...test].sort((a, b) => a - b);
    expect(all).toEqual(y.map((_, i) => i));
    expect(new Set(train).size + new Set(test).size).toBe(200);
    expect(train.some((i) => test.includes(i))).toBe(false);
    expect([...test].sort((a, b) => a - b)).toEqual(test);
  });

  it("keeps each class's proportion (round(f · n_c) per class)", () => {
    const { test } = stratifiedSplit(y, 0.25, 7);
    const pos = y.filter((v) => v === 1).length;
    expect(test.filter((i) => y[i] === 1).length).toBe(Math.floor(0.25 * pos + 0.5));
    expect(test.filter((i) => y[i] === 0).length).toBe(Math.floor(0.25 * (200 - pos) + 0.5));
  });

  it("is deterministic per seed and differs across seeds", () => {
    expect(stratifiedSplit(y, 0.2, 3)).toEqual(stratifiedSplit(y, 0.2, 3));
    expect(stratifiedSplit(y, 0.2, 3).test).not.toEqual(stratifiedSplit(y, 0.2, 4).test);
    expect(() => stratifiedSplit(y, 1, 0)).toThrow();
  });
});

describe("prepareSplit has no leakage", () => {
  const X = Array.from({ length: 60 }, (_, i) => [i, (i * 7) % 13, 5]);
  const y = X.map((_, i) => (i % 3 === 0 ? 1 : 0));

  it("standardizes the training rows to mean 0 and std 1 (a constant column is left at 0)", () => {
    const s = prepareSplit(X, y, { testFraction: 0.25, seed: 1 });
    for (let j = 0; j < 2; j++) {
      const col = s.train.X.map((r) => r[j]);
      const m = col.reduce((a, v) => a + v, 0) / col.length;
      expect(m).toBeCloseTo(0, 12);
      expect(Math.sqrt(col.reduce((a, v) => a + (v - m) ** 2, 0) / col.length)).toBeCloseTo(1, 12);
    }
    expect(s.scaler.std[2]).toBe(1);
    expect(s.train.X.every((r) => r[2] === 0)).toBe(true);
  });

  it("the scaler depends only on the training rows: changing every test row changes nothing in training", () => {
    const a = prepareSplit(X, y, { testFraction: 0.25, seed: 1 });
    const X2 = X.map((r, i) => (a.testIdx.includes(i) ? r.map((v) => v * 100 + 7) : r));
    const b = prepareSplit(X2, y, { testFraction: 0.25, seed: 1 });
    expect(b.scaler).toEqual(a.scaler);
    expect(b.train).toEqual(a.train);
    // and the test rows are transformed with those training statistics
    expect(b.test.X).toEqual(standardize(a.testIdx.map((i) => X2[i]), a.scaler));
    expect(a.scaler).not.toEqual(fitScaler(X));
  });

  it("selects columns before splitting", () => {
    const s = prepareSplit(X, y, { testFraction: 0.25, seed: 1, columns: [1] });
    expect(s.train.X[0]).toHaveLength(1);
  });
});

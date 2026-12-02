/**
 * Bundled real datasets: integrity (SHA-256 of the arrays, as written by
 * api/scripts/export_datasets.py) and agreement of the browser maths with NumPy on real data.
 */
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { leastSquares, stability } from "@/lib/ml/linreg";
import { DIABETES, IRIS, diabetesBMI, iris2D } from "./real";
import { canonicalJson, summarize } from "./spec";

const sha = (s: string) => createHash("sha256").update(s).digest("hex");

describe("diabetes (BMI → progression)", () => {
  it("matches its recorded checksum and size", () => {
    expect(sha(canonicalJson({ x: DIABETES.x, y: DIABETES.y }))).toBe(DIABETES.sha256);
    expect(DIABETES.x.length).toBe(442);
    expect(DIABETES.y.length).toBe(442);
  });

  it("least squares and the Hessian agree with NumPy (lstsq, eigvalsh)", () => {
    const { data } = diabetesBMI();
    const ls = leastSquares(data);
    const ref = DIABETES.reference;
    expect(ls.w).toBeCloseTo(ref.w, 9);
    expect(ls.b).toBeCloseTo(ref.b, 7);
    expect(ls.loss / ref.mse - 1).toBeLessThan(1e-12);
    const s = stability(data);
    expect(s.lambdaMin / ref.hessian_eigenvalues[0] - 1).toBeLessThan(1e-9);
    expect(s.lambdaMax / ref.hessian_eigenvalues[1] - 1).toBeLessThan(1e-12);
  });
});

describe("iris", () => {
  it("matches its recorded checksum, with 50 flowers per species", () => {
    expect(sha(canonicalJson({ X: IRIS.X, species: IRIS.species }))).toBe(IRIS.sha256);
    expect(IRIS.X.length).toBe(150);
    expect([0, 1, 2].map((s) => IRIS.species.filter((v) => v === s).length)).toEqual([50, 50, 50]);
  });

  it("per-feature statistics agree with NumPy (std with ddof = 0)", () => {
    const stats = summarize([0, 1, 2, 3].map((j) => ({ name: String(j), values: IRIS.X.map((r) => r[j]) })));
    stats.forEach((s, j) => {
      expect(s.mean).toBeCloseTo(IRIS.reference.mean[j], 12);
      expect(s.std).toBeCloseTo(IRIS.reference.std[j], 12);
    });
  });

  it("iris2D selects the requested columns", () => {
    const { X, spec } = iris2D([2, 3]);
    expect(X[0]).toEqual([IRIS.X[0][2], IRIS.X[0][3]]);
    expect(spec.n).toBe(150);
    expect(spec.preprocessing[0]).toMatch(/petal length has .*× the standard deviation of petal width/);
  });
});

describe("K-Means on Iris agrees with scikit-learn", () => {
  it.each([
    [[2, 3], "2,3"],
    [[0, 1], "0,1"],
  ] as const)("features %j: best of 10 k-means++ runs reaches scikit-learn's inertia", async (f, key) => {
    const { runKMeans } = await import("@/lib/ml/kmeans");
    const { X } = iris2D([f[0], f[1]]);
    const best = Math.min(...Array.from({ length: 10 }, (_, s) => runKMeans(X, 3, { method: "kmeans++", seed: s }).inertia));
    const ref = (IRIS.reference.kmeans3_inertia as Record<string, number>)[key];
    expect(Math.abs(best / ref - 1)).toBeLessThan(1e-12);
  });
});

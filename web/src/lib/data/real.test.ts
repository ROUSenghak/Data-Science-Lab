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

describe("breast cancer (Wisconsin diagnostic)", () => {
  it("matches its recorded checksum; 569 tumours, 212 malignant (y = 1)", async () => {
    const { BREAST_CANCER } = await import("./real");
    expect(sha(canonicalJson({ X: BREAST_CANCER.X, y: BREAST_CANCER.y }))).toBe(BREAST_CANCER.sha256);
    expect(BREAST_CANCER.X.length).toBe(569);
    expect(BREAST_CANCER.X[0]).toHaveLength(30);
    expect(BREAST_CANCER.y.filter((v) => v === 1).length).toBe(212);
  });

  it("the browser split chooses the same test rows as the Python port, and the scaler uses them correctly", async () => {
    const { BREAST_CANCER } = await import("./real");
    const { prepareSplit } = await import("./split");
    const ref = BREAST_CANCER.reference.split;
    const s = prepareSplit(BREAST_CANCER.X, BREAST_CANCER.y, { testFraction: ref.test_fraction, seed: ref.seed });
    expect(s.testIdx).toEqual(ref.test_idx);
    s.scaler.mean.forEach((m, j) => expect(m / ref.train_mean[j] - 1).toBeLessThan(1e-12));
    s.scaler.std.forEach((v, j) => expect(Math.abs(v / ref.train_std[j] - 1)).toBeLessThan(1e-12));
  });

  it.each(["fit_2d", "fit_all"] as const)("%s: the browser fit and test metrics agree with scikit-learn", async (key) => {
    const { BREAST_CANCER } = await import("./real");
    const { prepareSplit } = await import("./split");
    const { lambdaFromC, logits, newton, predictProba } = await import("@/lib/ml/logreg");
    const { auc, brier, calibration, logLossFromLogits, rocCurve } = await import("@/lib/ml/metrics");
    const ref = BREAST_CANCER.reference[key];
    const s = prepareSplit(BREAST_CANCER.X, BREAST_CANCER.y, { testFraction: 0.2, seed: 0, columns: ref.features });
    const fit = newton(s.train, { lambda: lambdaFromC(ref.C, s.train.y.length) });
    expect(fit.converged).toBe(true);
    // scikit-learn ran with tol = 1e-12, so both are the same optimum to ~1e-8
    fit.model.w.forEach((v, j) => expect(Math.abs(v - ref.coef[j])).toBeLessThan(1e-6));
    expect(Math.abs(fit.model.b - ref.intercept)).toBeLessThan(1e-6);
    const p = predictProba(s.test.X, fit.model);
    p.forEach((v, i) => expect(Math.abs(v - ref.test_p[i])).toBeLessThan(1e-6));
    // metrics computed from scikit-learn's own probabilities, so they test the metric code exactly
    const y = s.test.y;
    expect(auc(rocCurve(y, ref.test_p))).toBeCloseTo(ref.test_auc, 14);
    expect(brier(y, ref.test_p)).toBeCloseTo(ref.test_brier, 14);
    expect(logLossFromLogits(y, logits(s.test.X, fit.model))).toBeCloseTo(ref.test_log_loss, 7);
    const bins = calibration(y, ref.test_p, 10);
    expect(bins).toHaveLength(ref.calibration.fraction_positive.length);
    bins.forEach((b, k) => {
      expect(b.fracPos).toBeCloseTo(ref.calibration.fraction_positive[k], 14);
      expect(b.meanP).toBeCloseTo(ref.calibration.mean_predicted[k], 14);
    });
  });
});

describe("breast cancer: claims made by the lesson", () => {
  it("with all 30 features the training rows are linearly separable, so λ = 0 has no minimizer and overfits", async () => {
    const { breastCancerFits } = await import("@/labs/logistic-regression/realData");
    const { loss, predictProba } = await import("@/lib/ml/logreg");
    const [two, all, unpen] = breastCancerFits();
    const tr = unpen.split.train;
    // every training row on the correct side of the line: a separating hyperplane exists
    predictProba(tr.X, unpen.model).forEach((p, i) => expect(p >= 0.5).toBe(tr.y[i] === 1));
    // scaling it up lowers the loss further: the infimum 0 is not attained
    expect(loss(tr, { w: unpen.model.w.map((v) => 2 * v), b: 2 * unpen.model.b })).toBeLessThan(loss(tr, unpen.model));
    // and the overconfident model is worse on the held-out rows than the penalized one
    expect(unpen.testLogLoss).toBeGreaterThan(10 * all.testLogLoss);
    expect(unpen.brier).toBeGreaterThan(all.brier);
    // two features are not separable: the penalized fit leaves training errors
    expect(predictProba(two.split.train.X, two.model).some((p, i) => p >= 0.5 !== (two.split.train.y[i] === 1))).toBe(true);
  });
});

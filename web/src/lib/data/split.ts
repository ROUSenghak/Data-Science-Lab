/**
 * Train/test splitting and standardization without leakage.
 *
 * - `stratifiedSplit` is deterministic: per class (ascending label), the indices are shuffled by
 *   Fisher–Yates with mulberry32(seed) and the first round(f · n_c) go to the test set. The same
 *   algorithm is ported to Python in api/scripts/export_datasets.py, and real.test.ts checks that both
 *   choose the same rows.
 * - `prepareSplit` fits the scaler on the training rows only and applies those statistics to the
 *   test rows, so nothing about the test set influences training (split.test.ts).
 */
import { mulberry32 } from "@/lib/ml/random";

export function stratifiedSplit(y: readonly number[], testFraction: number, seed: number): { train: number[]; test: number[] } {
  if (!(testFraction > 0 && testFraction < 1)) throw new Error("testFraction must be in (0, 1)");
  const rnd = mulberry32(seed);
  const train: number[] = [];
  const test: number[] = [];
  for (const c of [...new Set(y)].sort((a, b) => a - b)) {
    const idx = y.flatMap((v, i) => (v === c ? [i] : []));
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    const k = Math.floor(testFraction * idx.length + 0.5);
    test.push(...idx.slice(0, k));
    train.push(...idx.slice(k));
  }
  const asc = (a: number, b: number) => a - b;
  return { train: train.sort(asc), test: test.sort(asc) };
}

export interface Scaler {
  mean: number[];
  /** Population standard deviation (÷ n, as scikit-learn's StandardScaler); 1 for a constant column. */
  std: number[];
}

export function fitScaler(X: readonly (readonly number[])[]): Scaler {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const mean = Array.from({ length: d }, (_, j) => X.reduce((s, r) => s + r[j], 0) / n);
  const std = mean.map((m, j) => Math.sqrt(X.reduce((s, r) => s + (r[j] - m) ** 2, 0) / n) || 1);
  return { mean, std };
}

export const standardize = (X: readonly (readonly number[])[], s: Scaler) => X.map((r) => r.map((v, j) => (v - s.mean[j]) / s.std[j]));

export interface PreparedSplit {
  trainIdx: number[];
  testIdx: number[];
  /** Fitted on the training rows only. */
  scaler: Scaler;
  train: { X: number[][]; y: number[] };
  test: { X: number[][]; y: number[] };
}

/** Select `columns`, split (stratified), fit the scaler on train, standardize both parts. */
export function prepareSplit(X: readonly (readonly number[])[], y: readonly number[], opts: { testFraction: number; seed: number; columns?: number[] }): PreparedSplit {
  const cols = opts.columns ?? Array.from({ length: X[0]?.length ?? 0 }, (_, j) => j);
  const pick = (idx: number[]) => idx.map((i) => cols.map((j) => X[i][j]));
  const { train, test } = stratifiedSplit(y, opts.testFraction, opts.seed);
  const scaler = fitScaler(pick(train));
  return {
    trainIdx: train,
    testIdx: test,
    scaler,
    train: { X: standardize(pick(train), scaler), y: train.map((i) => y[i]) },
    test: { X: standardize(pick(test), scaler), y: test.map((i) => y[i]) },
  };
}

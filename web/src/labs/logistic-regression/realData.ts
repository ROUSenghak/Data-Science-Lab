/**
 * The applied run on Breast Cancer Wisconsin, as pure functions (used at build time by the lesson
 * and in the browser by the playground): stratified 80/20 split with seed 0, scaler fitted on the
 * training rows, L2-penalized fit with scikit-learn's default C = 1 (λ = 1/(C·n_train)), metrics on
 * the test rows. real.test.ts checks the same pipeline against scikit-learn.
 */
import { BC_2D, BREAST_CANCER } from "@/lib/data/real";
import { prepareSplit, type PreparedSplit } from "@/lib/data/split";
import { lambdaFromC, logits, loss, newton, predictProba, sigmoid, type LogReg } from "@/lib/ml/logreg";
import { auc, brier, confusion, logLossFromLogits, rates, rocCurve } from "@/lib/ml/metrics";

export const SPLIT = { testFraction: 0.2, seed: 0 };
export const C = 1;

export interface BCFit {
  label: string;
  columns: number[];
  split: PreparedSplit;
  lambda: number;
  model: LogReg;
  iterations: number;
  trainLoss: number;
  testP: number[];
  testLogLoss: number;
  accuracy: number;
  recall: number | null;
  auc: number;
  brier: number;
}

export function fitBreastCancer(columns: number[] | null, label: string, c: number | null = C): BCFit {
  const cols = columns ?? BREAST_CANCER.feature_names.map((_, j) => j);
  const split = prepareSplit(BREAST_CANCER.X, BREAST_CANCER.y, { ...SPLIT, columns: cols });
  const lambda = c == null ? 0 : lambdaFromC(c, split.train.y.length);
  const r = newton(split.train, { lambda, maxIter: 200 });
  const testP = predictProba(split.test.X, r.model);
  const rt = rates(confusion(split.test.y, testP, 0.5));
  return {
    label,
    columns: cols,
    split,
    lambda,
    model: r.model,
    iterations: r.iterations,
    trainLoss: loss(split.train, r.model, 0),
    testP,
    testLogLoss: logLossFromLogits(split.test.y, logits(split.test.X, r.model)),
    accuracy: rt.accuracy,
    recall: rt.recall,
    auc: auc(rocCurve(split.test.y, testP)),
    brier: brier(split.test.y, testP),
  };
}

let cache: BCFit[] | null = null;
/** Two features and all 30 (both with C = 1), and all 30 without a penalty. Computed once. */
export function breastCancerFits(): BCFit[] {
  cache ??= [fitBreastCancer(BC_2D, "2 features (mean radius, mean texture)"), fitBreastCancer(null, "all 30 features"), fitBreastCancer(null, "all 30 features, no penalty (λ = 0)", null)];
  return cache;
}

/** Largest predicted probability gap from ½ on the test rows: how confident the model is. */
export const maxConfidence = (f: BCFit) => Math.max(...f.split.test.X.map((x) => Math.abs(sigmoid(x.reduce((s, v, j) => s + v * f.model.w[j], f.model.b)) - 0.5)));

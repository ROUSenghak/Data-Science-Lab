/**
 * Binary classification metrics from labels y ∈ {0, 1} and scores (probabilities).
 * Convention: predict positive iff p ≥ t. Undefined ratios (0/0) are null, never NaN.
 */
import { softplus } from "./logreg";

export interface Confusion {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export function confusion(y: readonly number[], p: readonly number[], threshold: number): Confusion {
  const c = { tp: 0, fp: 0, tn: 0, fn: 0 };
  y.forEach((yi, i) => {
    const pos = p[i] >= threshold;
    if (pos && yi === 1) c.tp++;
    else if (pos) c.fp++;
    else if (yi === 1) c.fn++;
    else c.tn++;
  });
  return c;
}

const ratio = (a: number, b: number) => (b === 0 ? null : a / b);

export interface Rates {
  accuracy: number;
  /** TP / (TP + FP): of the predicted positives, the fraction that are positive. */
  precision: number | null;
  /** TP / (TP + FN), also sensitivity or true-positive rate. */
  recall: number | null;
  /** TN / (TN + FP). */
  specificity: number | null;
  /** FP / (FP + TN) = 1 − specificity. */
  fpr: number | null;
  f1: number | null;
  /** Mean of recall and specificity: 0.5 for any constant prediction. */
  balancedAccuracy: number | null;
}

export function rates(c: Confusion): Rates {
  const n = c.tp + c.fp + c.tn + c.fn;
  const precision = ratio(c.tp, c.tp + c.fp);
  const recall = ratio(c.tp, c.tp + c.fn);
  const specificity = ratio(c.tn, c.tn + c.fp);
  return {
    accuracy: (c.tp + c.tn) / n,
    precision,
    recall,
    specificity,
    fpr: ratio(c.fp, c.fp + c.tn),
    f1: ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn),
    balancedAccuracy: recall != null && specificity != null ? (recall + specificity) / 2 : null,
  };
}

export interface RocPoint {
  /** Predict positive iff score ≥ threshold (∞ for the first point: nothing positive). */
  threshold: number;
  fpr: number;
  tpr: number;
}

/**
 * ROC curve: one point per distinct score, from the highest threshold down. Tied scores enter
 * together, so a tie between classes is a diagonal segment (as in scikit-learn's roc_curve).
 */
export function rocCurve(y: readonly number[], score: readonly number[]): RocPoint[] {
  const P = y.filter((v) => v === 1).length;
  const N = y.length - P;
  const order = score.map((s, i) => i).sort((a, b) => score[b] - score[a]);
  const pts: RocPoint[] = [{ threshold: Infinity, fpr: 0, tpr: 0 }];
  let tp = 0;
  let fp = 0;
  for (let k = 0; k < order.length; ) {
    const s = score[order[k]];
    while (k < order.length && score[order[k]] === s) {
      if (y[order[k]] === 1) tp++;
      else fp++;
      k++;
    }
    pts.push({ threshold: s, fpr: N ? fp / N : 0, tpr: P ? tp / P : 0 });
  }
  return pts;
}

/** Area under a ROC curve (trapezoidal rule; exact for the step-and-diagonal curve above). */
export function auc(roc: RocPoint[]): number {
  let a = 0;
  for (let k = 1; k < roc.length; k++) a += ((roc[k].fpr - roc[k - 1].fpr) * (roc[k].tpr + roc[k - 1].tpr)) / 2;
  return a;
}

export interface CalibrationBin {
  lo: number;
  hi: number;
  count: number;
  /** Mean predicted probability in the bin. */
  meanP: number;
  /** Observed fraction of positives in the bin. */
  fracPos: number;
}

/**
 * Reliability diagram data: `nBins` equal-width bins of predicted probability, empty bins dropped.
 * Bin edges and assignment follow scikit-learn's calibration_curve(strategy="uniform").
 */
export function calibration(y: readonly number[], p: readonly number[], nBins = 10): CalibrationBin[] {
  const step = 1 / nBins;
  const inner = Array.from({ length: nBins - 1 }, (_, k) => (k + 1) * step);
  const acc = Array.from({ length: nBins }, () => ({ count: 0, sumP: 0, pos: 0 }));
  p.forEach((pi, i) => {
    let bin = 0;
    while (bin < inner.length && inner[bin] < pi) bin++;
    acc[bin].count++;
    acc[bin].sumP += pi;
    acc[bin].pos += y[i];
  });
  return acc.flatMap((a, k) => (a.count ? [{ lo: k * step, hi: (k + 1) * step, count: a.count, meanP: a.sumP / a.count, fracPos: a.pos / a.count }] : []));
}

/** Brier score: mean squared difference between probability and outcome. */
export const brier = (y: readonly number[], p: readonly number[]) => y.reduce((s, yi, i) => s + (p[i] - yi) ** 2, 0) / y.length;

/** Mean cross-entropy computed from logits (finite even when σ(z) rounds to 0 or 1). */
export const logLossFromLogits = (y: readonly number[], z: readonly number[]) => y.reduce((s, yi, i) => s + softplus(z[i]) - yi * z[i], 0) / y.length;

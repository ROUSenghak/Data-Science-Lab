/**
 * Dataset specifications: what an experiment's data is, where it comes from, and what one sample
 * looks like. Kept separate from the arrays themselves, so the same spec type describes synthetic
 * generators, bundled real data and (later) images, sequences, text and graphs.
 */

export type Modality = "tabular" | "image" | "sequence" | "text" | "graph";
export type Task = "regression" | "clustering" | "classification" | "forecasting" | "generation";

export interface Variable {
  name: string;
  /** Symbol in the lesson's notation (TeX), e.g. "x" or "x_{i1}". */
  tex?: string;
  description: string;
  unit?: string;
  type: "continuous" | "integer" | "categorical";
}

export type Provenance =
  | {
      kind: "synthetic";
      /** Data-generating process, TeX, one display line per entry. */
      process: string[];
      seed: number;
      /** Which implementation draws the data (the browser generator or a Python template). */
      generator: string;
    }
  | { kind: "real"; source: string; url: string; license: string; sha256: string; exportedWith: string };

export interface DatasetSpec {
  id: string;
  name: string;
  task: Task;
  modality: Modality;
  n: number;
  /** What one sample is, in words. */
  sample: string;
  /** Array shapes (TeX). */
  shape: string;
  inputs: Variable[];
  /** Absent for unsupervised tasks. A reference labelling that is not used for fitting goes in `reference`. */
  target?: Variable;
  /** Labels that exist but are not used by the algorithm (e.g. species for clustering). */
  reference?: Variable;
  provenance: Provenance;
  preprocessing: string[];
  /** Train/validation/test protocol, or why there is none. */
  split: string;
}

export interface ColumnSummary {
  name: string;
  mean: number;
  /** Population standard deviation (÷ n), as NumPy's default. */
  std: number;
  min: number;
  max: number;
}

export function summarize(columns: { name: string; values: readonly number[] }[]): ColumnSummary[] {
  return columns.map(({ name, values }) => {
    const n = values.length;
    const mean = values.reduce((a, v) => a + v, 0) / n;
    const std = Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / n);
    return { name, mean, std, min: Math.min(...values), max: Math.max(...values) };
  });
}

/**
 * Canonical JSON of the data arrays (keys sorted, no whitespace): the same bytes that
 * api/scripts/export_datasets.py hashes, so a checksum can be verified on either side.
 */
export function canonicalJson(arrays: Record<string, unknown>): string {
  const sorted = Object.fromEntries(Object.keys(arrays).sort().map((k) => [k, arrays[k]]));
  return JSON.stringify(sorted);
}

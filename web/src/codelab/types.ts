/** Wire types for the Python execution service (api/app/main.py). */

export interface ParamSpec {
  name: string;
  label: string;
  kind: "int" | "float";
  min: number;
  max: number;
  step: number;
  default: number;
  description: string;
}

export interface Environment {
  python: string;
  numpy: string;
  torch: string;
  sklearn: string;
}

export interface ExperimentMeta {
  id: string;
  lab: string;
  framework: "numpy" | "pytorch" | "sklearn";
  title: string;
  summary: string;
  execution: "educational-implementation" | "library";
  notes: string[];
  source: string;
  param_lines: Record<string, number>;
  params: ParamSpec[];
  steps: { id: string; title: string; summary: string }[];
  step_groups: { id: string; start: number; end: number }[];
  environment: Environment;
}

export interface VarView {
  type: string;
  value: string;
  shape?: number[];
  dtype?: string;
  grad_fn?: string;
}

/** Canonical linear-regression state, mapped from each script's own variables by the server's watch expressions. */
export interface LinRegState {
  x?: number[] | null;
  y?: number[] | null;
  w?: number | null;
  b?: number | null;
  y_hat?: (number | null)[] | null;
  loss?: number | null;
  dw?: number | null;
  db?: number | null;
  epoch?: number | null;
  lr?: number | null;
  theta?: number[] | null;
  /** scikit-learn lstsq outputs (rank_, singular_). */
  rank?: number | null;
  singular?: number[] | null;
}

/** Canonical K-Means state (kmeans-numpy and kmeans-sklearn watch expressions). */
export interface KMeansState {
  X?: [number, number][] | null;
  k?: number | null;
  centroids?: [number, number][] | null;
  centroids_init?: [number, number][] | null;
  labels?: number[] | null;
  prev_labels?: number[] | null;
  /** n × k squared Euclidean distances. */
  sq_dist?: number[][] | null;
  /** Objective: after the assignment step J(c⁽ᵗ⁾, μ⁽ᵗ⁻¹⁾), after the update J(c⁽ᵗ⁾, μ⁽ᵗ⁾). */
  J?: number | null;
  counts?: number[] | null;
  sums?: [number, number][] | null;
  shift?: number[] | null;
  n_changed?: number | null;
  /** Python loop index (0-based); iteration t = iteration + 1. */
  iteration?: number | null;
  inertia?: number | null;
  init_method?: number | null;
  /** scikit-learn only. */
  n_iter?: number | null;
  /** Euclidean distances from model.transform(X). */
  dist?: number[][] | null;
  check_labels?: number[] | null;
  check_J?: number | null;
  n_init?: number | null;
}

export interface Snapshot<S = LinRegState> {
  index: number;
  step: string;
  lines: [number, number];
  state: S;
  locals: Record<string, VarView>;
  removed: string[];
}

export interface RunResponse<S = LinRegState> {
  experiment_id: string;
  params: Record<string, number>;
  source: string;
  snapshots: Snapshot<S>[];
  stdout: string;
  warnings: string[];
  error: string | null;
  elapsed_ms: number;
  environment: Environment;
}

/** Canonical logistic-regression state (logreg-numpy, logreg-pytorch, logreg-sklearn watch expressions). */
export interface LogRegState {
  dataset?: number | null;
  /** Standardized training and test rows (null when too large to trace, e.g. 30 features). */
  X_train?: number[][] | null;
  y_train?: number[] | null;
  X_test?: number[][] | null;
  y_test?: number[] | null;
  /** Scaler statistics of the training rows (NumPy, PyTorch). */
  mu?: number[] | null;
  sd?: number[] | null;
  w?: number[] | null;
  b?: number | null;
  /** Training probabilities σ(z) of the latest forward pass. */
  p?: number[] | null;
  /** Objective: mean cross-entropy + (λ/2)‖w‖². */
  loss?: number | null;
  /** NumPy: full gradient (with λw). PyTorch: .grad, the cross-entropy term only. */
  dw?: number[] | null;
  db?: number | null;
  epoch?: number | null;
  lr?: number | null;
  l2?: number | null;
  threshold?: number | null;
  p_test?: number[] | null;
  tp?: number | null;
  fp?: number | null;
  fn?: number | null;
  tn?: number | null;
  accuracy?: number | null;
  /** scikit-learn only. */
  n_iter?: number | null;
  C?: number | null;
  auc?: number | null;
  grad_w?: number[] | null;
  grad_b?: number | null;
  n_train?: number | null;
  all_features?: number | null;
}

/** Canonical MLP state (mlp-numpy and mlp-pytorch watch expressions). W1 is d × H in both. */
export interface MlpState {
  X?: number[][] | null;
  y?: number[] | null;
  W1?: number[][] | null;
  b1?: number[] | null;
  W2?: number[] | null;
  b2?: number | null;
  p?: number[] | null;
  loss?: number | null;
  dW1?: number[][] | null;
  db1?: number[] | null;
  dW2?: number[] | null;
  db2?: number | null;
  epoch?: number | null;
  lr?: number | null;
  activation?: number | null;
  accuracy?: number | null;
  /** NumPy only: per-unit summaries of the hidden layer, recorded by the tracer. */
  unit_mean?: number[] | null;
  unit_active?: number[] | null;
}

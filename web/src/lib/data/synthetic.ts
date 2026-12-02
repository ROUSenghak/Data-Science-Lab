/**
 * Specifications of the synthetic generators in lib/ml (linreg.generateDataset,
 * kmeans.generateClusters, kmeans.generateClusters3D). The processes below transcribe that code;
 * synthetic.test.ts checks the statements that can be checked (sizes, seeds, group proportions).
 */
import type { GaussianConfig } from "@/lib/ml/classification";
import type { ClusterDataKind } from "@/lib/ml/kmeans";
import type { DataConfig } from "@/lib/ml/linreg";
import type { DatasetSpec } from "./spec";

export function linregSyntheticSpec(cfg: DataConfig, centered = false): DatasetSpec {
  const { n, noise, seed, xMin = 0, xMax = 4, trueW = 2, trueB = 1 } = cfg;
  const total = n + (cfg.outlier ? 1 : 0);
  const f = cfg.nonlinear ? "0.4x_i^2 + 0.4x_i + 1" : `${trueW}x_i + ${trueB}`;
  return {
    id: "linreg-synthetic",
    name: cfg.nonlinear ? "Synthetic curved data" : "Synthetic linear data",
    task: "regression",
    modality: "tabular",
    n: total,
    sample: "One pair (xᵢ, yᵢ): a scalar feature and a scalar target.",
    shape: `\\mathbf x,\\ \\mathbf y \\in \\mathbb R^{${total}}`,
    inputs: [{ name: "x", tex: "x", description: "Feature, drawn uniformly", type: "continuous" }],
    target: { name: "y", tex: "y", description: cfg.nonlinear ? "Quadratic function of x plus Gaussian noise" : "Linear function of x plus Gaussian noise", type: "continuous" },
    provenance: {
      kind: "synthetic",
      process: [`x_i \\sim \\mathcal U(${xMin}, ${xMax}),\\quad \\varepsilon_i \\sim \\mathcal N(0, ${noise}^2)`, `y_i = ${f} + \\varepsilon_i,\\quad i = 1,\\dots,${n}`],
      seed,
      generator: "linreg.generateDataset (mulberry32 + Box–Muller), in the browser",
    },
    preprocessing: [
      ...(cfg.outlier ? [`One gross outlier appended at (x, y) = (${(xMax * 0.95).toFixed(1)}, −2).`] : []),
      centered ? "Feature centered: xᵢ ← xᵢ − x̄ (x̄ computed on this dataset)." : "None.",
    ],
    split: "None: the fit and the optimizer are studied on the data they are fitted to.",
  };
}

const CLUSTER_PROCESS: Record<ClusterDataKind, (s: string) => string[]> = {
  blobs: (s) => [`3\\text{ equal groups},\\quad x \\sim \\mathcal N\\big(m_g,\\ (0.8${s})^2 I\\big)`, "m = (-3,-2),\\ (3,-1.5),\\ (0,3)"],
  overlapping: (s) => [`3\\text{ equal groups},\\quad x \\sim \\mathcal N\\big(m_g,\\ (1.0${s})^2 I\\big)`, "m = (-1.3,-0.8),\\ (1.3,-0.8),\\ (0,1.4)"],
  elongated: (s) => [
    `3\\text{ equal groups},\\quad x \\sim \\mathcal N\\big(m_g,\\ \\operatorname{diag}((2.6${s})^2, (0.35${s})^2)\\big)`,
    "m = (0,-2.4),\\ (0,0),\\ (0,2.4),\\ \\text{then all points rotated by } \\pi/7",
  ],
  unequal: (s) => [`\\text{sizes } 6:1:1,\\quad \\sigma = 1.7${s},\\ 0.3${s},\\ 0.3${s}`, "m = (-1.6,0),\\ (2.6,1.6),\\ (2.6,-1.6)"],
  rings: (s) => [`\\text{radii } 1.2 \\text{ and } 3.6 \\text{ (sizes } 1:2),\\ \\text{angle} \\sim \\mathcal U(0, 2\\pi)`, `\\text{plus } \\mathcal N\\big(0, (0.18${s})^2 I\\big) \\text{ noise}`],
  moons: (s) => ["\\text{two interleaved half-circles of radius 2 (equal sizes)}", `\\text{plus } \\mathcal N\\big(0, (0.15${s})^2 I\\big) \\text{ noise}`],
  uniform: () => ["x \\sim \\mathcal U\\big([-3, 3]^2\\big)\\quad \\text{(no groups)}"],
};

export function clusterSyntheticSpec(kind: ClusterDataKind, label: string, n: number, seed: number, spread: number, added = 0): DatasetSpec {
  const s = spread === 1 ? "" : `\\cdot ${spread}`;
  return {
    id: `clusters-${kind}`,
    name: `Synthetic: ${label}`,
    task: "clustering",
    modality: "tabular",
    n: n + added,
    sample: "One point xᵢ ∈ ℝ² (two features, no label).",
    shape: `X \\in \\mathbb R^{${n + added}\\times 2}`,
    inputs: [
      { name: "x₁", tex: "x_1", description: "First coordinate", type: "continuous" },
      { name: "x₂", tex: "x_2", description: "Second coordinate", type: "continuous" },
    ],
    reference: kind === "uniform" ? undefined : { name: "generating group", description: "The group each point was drawn from. Not used by K-Means; only for comparison.", type: "categorical" },
    provenance: { kind: "synthetic", process: CLUSTER_PROCESS[kind](s), seed, generator: "kmeans.generateClusters (mulberry32 + Box–Muller), in the browser" },
    preprocessing: added ? [`${added} point(s) added by hand.`] : ["None."],
    split: "None: clustering is evaluated on the data it partitions.",
  };
}

export type LogRegSynthetic =
  | ({ kind: "gaussian" } & GaussianConfig)
  | { kind: "separable"; n: number; margin: number; seed: number }
  | { kind: "xor"; n: number; spread: number; seed: number };

/** Specs of lib/ml/classification.ts generators (generateGaussian, generateSeparable, generateXor). */
export function logregSyntheticSpec(c: LogRegSynthetic, split = "None: the figure studies the fit and the optimizer on the data being fitted."): DatasetSpec {
  const process: Record<LogRegSynthetic["kind"], string[]> = {
    gaussian:
      c.kind === "gaussian"
        ? [
            `n_1 = \\operatorname{round}(${c.positiveFraction}\\cdot ${c.n}) \\text{ points of class 1, the rest class 0}`,
            `x \\mid y \\sim \\mathcal N\\big(\\pm\\tfrac{${c.separation}}{2}\\cdot\\tfrac{(1,1)}{\\sqrt 2},\\ I\\big)\\quad (+ \\text{ for } y = 1)`,
          ]
        : [],
    separable: c.kind === "separable" ? ["x \\sim \\mathcal U([-3,3]^2),\\quad y = [\\,0.8x_1 + 0.6x_2 > 0\\,]", `\\text{points with } |0.8x_1 + 0.6x_2| < ${c.margin} \\text{ rejected}`] : [],
    xor: c.kind === "xor" ? [`\\text{4 equal blobs } \\mathcal N\\big((\\pm1.5, \\pm1.5),\\ ${c.spread}^2 I\\big)`, "y = 1 \\text{ for the blobs with } x_1x_2 > 0"] : [],
  };
  const name = { gaussian: "Synthetic: two Gaussian classes", separable: "Synthetic: linearly separable", xor: "Synthetic: XOR" }[c.kind];
  return {
    id: `logreg-${c.kind}`,
    name,
    task: "classification",
    modality: "tabular",
    n: c.n,
    sample: "One point xᵢ ∈ ℝ² and its class yᵢ ∈ {0, 1}.",
    shape: `X \\in \\mathbb R^{${c.n}\\times 2},\\ \\mathbf y \\in \\{0,1\\}^{${c.n}}`,
    inputs: [
      { name: "x₁", tex: "x_1", description: "First coordinate", type: "continuous" },
      { name: "x₂", tex: "x_2", description: "Second coordinate", type: "continuous" },
    ],
    target: { name: "class", tex: "y", description: "Class label (0 or 1)", type: "categorical" },
    provenance: { kind: "synthetic", process: process[c.kind], seed: c.seed, generator: "lib/ml/classification.ts (mulberry32 + Box–Muller), in the browser" },
    preprocessing: ["None: the features are already on a common scale."],
    split,
  };
}

/**
 * Real datasets bundled with the site (a few kilobytes each), exported from scikit-learn's copies
 * by api/scripts/export_datasets.py. Each file carries its source, licence, a SHA-256 of the data
 * arrays and reference statistics computed with NumPy; real.test.ts checks all of them.
 */
import breastCancerJson from "@/data/real/breast-cancer.json";
import diabetesJson from "@/data/real/diabetes-bmi.json";
import irisJson from "@/data/real/iris.json";
import type { Dataset } from "@/lib/ml/linreg";
import { summarize, type DatasetSpec } from "./spec";

export const DIABETES = diabetesJson;
export const IRIS = irisJson;
export const BREAST_CANCER = breastCancerJson;

export function diabetesBMI(): { data: Dataset; spec: DatasetSpec } {
  const d = DIABETES;
  return {
    data: { x: d.x, y: d.y },
    spec: {
      id: d.id,
      name: d.name,
      task: "regression",
      modality: "tabular",
      n: d.x.length,
      sample: "One patient: body mass index at baseline and disease progression one year later.",
      shape: `\\mathbf x,\\ \\mathbf y \\in \\mathbb R^{${d.x.length}}`,
      inputs: [{ name: "bmi", tex: "x", description: d.x_description, unit: "kg/m²", type: "continuous" }],
      target: { name: "progression", tex: "y", description: d.y_description, type: "continuous" },
      provenance: { kind: "real", source: d.source, url: d.url, license: d.license, sha256: d.sha256, exportedWith: d.exported_with },
      preprocessing: ["Raw values (scikit-learn's scaled=False): BMI in kg/m², not standardized. The other nine baseline variables are not used here."],
      split: "None: the line is fitted to all 442 patients to study the fit and the optimization, not to estimate prediction error.",
    },
  };
}

export type IrisFeature = 0 | 1 | 2 | 3;

/** Two of the four Iris measurements as 2-D points, with the species as reference labels. */
export function iris2D(features: [IrisFeature, IrisFeature]): { X: [number, number][]; species: number[]; spec: DatasetSpec } {
  const d = IRIS;
  const [a, b] = features;
  const X = d.X.map((row) => [row[a], row[b]] as [number, number]);
  const name = (f: IrisFeature) => d.feature_names[f];
  const [sa, sb] = summarize([0, 1].map((j) => ({ name: "", values: X.map((p) => p[j]) })));
  const [big, small, ratio] = sa.std >= sb.std ? [a, b, sa.std / sb.std] : [b, a, sb.std / sa.std];
  return {
    X,
    species: d.species,
    spec: {
      id: `iris-${a}-${b}`,
      name: `${d.name}: ${name(a)} × ${name(b)}`,
      task: "clustering",
      modality: "tabular",
      n: X.length,
      sample: `One flower: its ${name(a)} and ${name(b)} in cm.`,
      shape: `X \\in \\mathbb R^{${X.length}\\times 2}`,
      inputs: [
        { name: name(a), tex: "x_1", description: `${name(a)} (cm)`, unit: "cm", type: "continuous" },
        { name: name(b), tex: "x_2", description: `${name(b)} (cm)`, unit: "cm", type: "continuous" },
      ],
      reference: { name: "species", description: `${d.species_names.join(", ")} (50 each). Not used by K-Means; only for comparison.`, type: "categorical" },
      provenance: { kind: "real", source: d.source, url: d.url, license: d.license, sha256: d.sha256, exportedWith: d.exported_with },
      preprocessing: [
        `Raw measurements in cm, not standardized. Both features share a unit, but ${name(big)} has ${ratio.toFixed(1)}× the standard deviation of ${name(small)}, so it contributes more to squared distances.`,
      ],
      split: "None: clustering is evaluated on the data it partitions (J, silhouette, agreement with the species).",
    },
  };
}

/** Columns of the breast-cancer data used by the 2-D views: mean radius and mean texture. */
export const BC_2D: [number, number] = [0, 1];

/**
 * Breast Cancer Wisconsin (Diagnostic): 569 tumours, 30 features, y = 1 for malignant.
 * `columns` selects features (default: all 30); the arrays are raw (unstandardized) values.
 */
export function breastCancer(columns?: number[]): { X: number[][]; y: number[]; names: string[]; spec: DatasetSpec } {
  const d = BREAST_CANCER;
  const cols = columns ?? d.feature_names.map((_, j) => j);
  const X = d.X.map((row) => cols.map((j) => row[j]));
  const names = cols.map((j) => d.feature_names[j]);
  const pos = d.y.filter((v) => v === 1).length;
  const all = cols.length === d.feature_names.length;
  return {
    X,
    y: d.y,
    names,
    spec: {
      id: all ? d.id : `${d.id}-${cols.join("-")}`,
      name: all ? d.name : `${d.name}: ${names.join(" × ")}`,
      task: "classification",
      modality: "tabular",
      n: X.length,
      sample: "One tumour: features of the cell nuclei measured on a digitized image of a fine-needle aspirate, and the diagnosis.",
      shape: `X \\in \\mathbb R^{${X.length}\\times ${cols.length}},\\ \\mathbf y \\in \\{0,1\\}^{${X.length}}`,
      inputs: all
        ? [{ name: "30 features", tex: "x_{i1},\\dots,x_{i,30}", description: "Mean, standard error and largest (“worst”) value over the nuclei in the image of 10 measurements: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension", type: "continuous" }]
        : names.map((nm, k) => ({ name: nm, tex: `x_${k + 1}`, description: FEATURE_TEXT[nm] ?? nm, type: "continuous" as const })),
      target: { name: "diagnosis", tex: "y", description: `1 = malignant (${pos}), 0 = benign (${X.length - pos})`, type: "categorical" },
      provenance: { kind: "real", source: d.source, url: d.url, license: d.license, sha256: d.sha256, exportedWith: d.exported_with },
      preprocessing: [
        "Label recoded so that the positive class is malignant (scikit-learn stores malignant as 0).",
        "Features standardized with the mean and standard deviation of the training rows only; the test rows reuse those statistics.",
        ...(all ? [] : ["The other 28 features are not used in this view."]),
      ],
      split: "Stratified 80/20 train/test split with a fixed seed (lib/data/split.ts); 456 training and 113 test tumours, each with the full data's malignant fraction. Every reported metric is computed on the test rows.",
    },
  };
}

const FEATURE_TEXT: Record<string, string> = {
  "mean radius": "Mean distance from the centre of a nucleus to its perimeter (image units), averaged over the nuclei",
  "mean texture": "Standard deviation of grey-scale values inside the nuclei, averaged",
};

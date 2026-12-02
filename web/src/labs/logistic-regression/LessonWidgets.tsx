"use client";

import { useMemo } from "react";
import { BC_2D, breastCancer } from "@/lib/data/real";
import { generateGaussian } from "@/lib/ml/classification";
import { BoundaryExplorer, SigmoidExplorer, ThresholdExplorer } from "./explorers";
import { breastCancerFits } from "./realData";

export const LESSON_GAUSSIAN = { n: 120, separation: 2.5, positiveFraction: 0.5, seed: 4 };

/** p(malignant | mean radius) on all 569 tumours (raw units). */
export function LessonSigmoid() {
  const { X, y } = useMemo(() => breastCancer([BC_2D[0]]), []);
  const x = useMemo(() => X.map((r) => r[0]), [X]);
  return <SigmoidExplorer x={x} y={y} xLabel="mean radius (image units)" classNames={["benign", "malignant"]} />;
}

export function LessonBoundary() {
  const data = useMemo(() => generateGaussian(LESSON_GAUSSIAN), []);
  return <BoundaryExplorer data={data} defaults={{ epochs: 60 }} />;
}

export function LessonThreshold() {
  const f = useMemo(() => breastCancerFits()[0], []);
  return <ThresholdExplorer y={f.split.test.y} p={f.testP} classNames={["benign", "malignant"]} />;
}

"use client";

import { useMemo } from "react";
import { generateDataset } from "@/lib/ml/linreg";
import { LESSON_DATA } from "./example";
import { FitExplorer, GradientDescentExplorer } from "./explorers";

const useLessonData = () => useMemo(() => generateDataset(LESSON_DATA), []);

/** Residuals and their squares for a line you choose (the loss surface itself is in LessonGD). */
export function LessonFit() {
  return <FitExplorer data={useLessonData()} compact />;
}

export function LessonGD() {
  return <GradientDescentExplorer data={useLessonData()} defaultDetailed />;
}

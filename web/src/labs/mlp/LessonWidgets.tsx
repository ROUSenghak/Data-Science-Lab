"use client";

import { TrainingExplorer } from "./explorers";

export { BackpropGraph } from "./BackpropGraph";

export function LessonTraining() {
  return <TrainingExplorer compact defaults={{ kind: "xor", H: 4, lr: 1, epochs: 400 }} />;
}

"use client";

import { useMemo } from "react";
import { DatasetCard } from "@/components/data/DatasetCard";
import { ExecutionBadge, Expand, SectionHeading } from "@/components/ui/primitives";
import type { DatasetSpec } from "@/lib/data/spec";
import { BackpropGraph } from "./BackpropGraph";
import { DeadReluExperiment, InitExperiment, mlpData, TrainingExplorer } from "./explorers";

export function mlpSpec(kind: "xor" | "moons" | "circles", n: number, noise: number, seed: number): DatasetSpec {
  const process = {
    xor: [`\\text{4 equal blobs } \\mathcal N\\big((\\pm1.5, \\pm1.5),\\ ${noise + 0.2}^2 I\\big)`, "y = 1 \\text{ for the blobs with } x_1x_2 > 0"],
    moons: ["t \\sim \\mathcal U(0, \\pi):\\ y{=}0: (\\cos t, \\sin t),\\ \\ y{=}1: (1 - \\cos t, \\tfrac12 - \\sin t)", `\\text{shifted by } (-\\tfrac12, -\\tfrac14),\\ + \\mathcal N(0, ${noise}^2 I)`],
    circles: ["t \\sim \\mathcal U(0, 2\\pi):\\ \\text{radius } 1.6\\ (y{=}0),\\ 0.7\\ (y{=}1)", `+ \\mathcal N(0, ${noise}^2 I)`],
  }[kind];
  return {
    id: `mlp-${kind}`,
    name: `Synthetic: ${kind === "xor" ? "XOR" : kind === "moons" ? "two moons" : "two circles"}`,
    task: "classification",
    modality: "tabular",
    n,
    sample: "One point xᵢ ∈ ℝ² and its class yᵢ ∈ {0, 1}.",
    shape: `X \\in \\mathbb R^{${n}\\times 2},\\ \\mathbf y \\in \\{0,1\\}^{${n}}`,
    inputs: [
      { name: "x₁", tex: "x_1", description: "First coordinate", type: "continuous" },
      { name: "x₂", tex: "x_2", description: "Second coordinate", type: "continuous" },
    ],
    target: { name: "class", tex: "y", description: "Class label; equal class sizes", type: "categorical" },
    provenance: { kind: "synthetic", process, seed, generator: "lib/ml/classification.ts (mulberry32 + Box–Muller), in the browser" },
    preprocessing: ["None: both coordinates are already centred and on the same scale."],
    split: "Stratified 70/30 train/test split (seed 0) in the training explorer: 140 points train the network, 60 are only evaluated.",
  };
}

export function MlpLab() {
  const d = useMemo(() => mlpData("moons", 200, 0.2, 1), []);
  return (
    <div className="min-w-0">
      <div className="mb-2 flex justify-end">
        <ExecutionBadge kind="browser" />
      </div>
      <Expand title="About the data: XOR, two moons, two circles (n = 200 each)">
        <DatasetCard spec={mlpSpec("moons", 200, 0.2, 1)} columns={["x₁", "x₂", "y"]} rows={d.X.map((x, i) => [x[0], x[1], d.y[i]])} />
        <p className="mt-2 text-[12.5px] text-fg-3">XOR and circles are generated the same way (see the lesson); the explorer&apos;s noise slider changes the noise of all three.</p>
      </Expand>

      <SectionHeading id="training" kicker="1">
        Training and hidden features
      </SectionHeading>
      <p className="mb-4 max-w-3xl text-[15px] text-fg-2">
        Pick a dataset and a width, play the run, and watch the hidden units turn into the pieces of the boundary. Compare train and test loss, try H = 1 or 2, ReLU with a large η, and init scale 0.
      </p>
      <TrainingExplorer />

      <SectionHeading id="backprop" kicker="2">
        Backpropagation, node by node
      </SectionHeading>
      <p className="mb-4 max-w-3xl text-[15px] text-fg-2">One sample through a 2-2-1 network. Step backwards from the loss: each gradient is the next node&apos;s gradient times one local derivative.</p>
      <BackpropGraph />

      <SectionHeading id="initialization" kicker="3">
        Initialization scale
      </SectionHeading>
      <InitExperiment />

      <SectionHeading id="dead-relu" kicker="4">
        Dead ReLUs
      </SectionHeading>
      <DeadReluExperiment />
    </div>
  );
}

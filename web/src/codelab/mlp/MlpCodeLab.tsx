"use client";

import { useState } from "react";
import { SeriesPlot } from "@/components/plot/SeriesPlot";
import { Button } from "@/components/ui/controls";
import { Panel } from "@/components/ui/primitives";
import { boxOf, ProbabilityMap, UnitMaps } from "@/labs/mlp/plots";
import { findStepBy, foldTrace } from "../fold";
import { CodePanel, OfflineNotice, OutputPanel, ProvenanceKey, ReplayToolbar, RunCallouts, VariablesPanel } from "../shell";
import type { MlpState, Snapshot } from "../types";
import { useCodeLab } from "../useCodeLab";
import { forwardParams, MlpInspector, type MFrame } from "./MlpInspector";

const FRAMEWORKS = [
  { id: "mlp-numpy", key: "numpy", label: "NumPy", file: "mlp_numpy.py" },
  { id: "mlp-pytorch", key: "pytorch", label: "PyTorch", file: "mlp_pytorch.py" },
] as const;
type FrameworkKey = (typeof FRAMEWORKS)[number]["key"];
const fold = (snaps: Snapshot<MlpState>[]): MFrame[] => foldTrace(snaps);

const PRESETS: { label: string; params: Record<string, number> }[] = [
  { label: "XOR", params: { dataset: 0 } },
  { label: "moons, 8 units", params: { dataset: 1, hidden: 8, epochs: 200, learning_rate: 2 } },
  { label: "circles, ReLU", params: { dataset: 2, activation: 1, hidden: 8, epochs: 200, learning_rate: 1 } },
  { label: "zero init", params: { init_scale: 0 } },
  { label: "ReLU, η = 15", params: { dataset: 1, activation: 1, hidden: 8, epochs: 100, learning_rate: 15 } },
];

const LOOP = new Set(["hidden", "output", "loss", "backward_output", "backward_hidden", "update", "zero_grad", "forward", "backward"]);

export function MlpCodeLab() {
  const [point, setPoint] = useState(0);
  const lab = useCodeLab<FrameworkKey, MlpState, MFrame>({ frameworks: FRAMEWORKS, fold });
  const { fw, run, frames, frame, i, last } = lab;
  if (lab.loadError?.offline) return <OfflineNotice onRetry={lab.retry} />;
  const st = frame?.state;
  const step = frame?.snap.step;
  const stepInfo = lab.meta?.steps.find((q) => q.id === step);
  const epoch = frame && LOOP.has(frame.snap.step) ? frame.state.epoch : null;
  const total = frames.filter((f) => f.snap.step === "loss").length;
  const model = frames.length ? forwardParams(frames, i) : null;
  const X = st?.X ?? null;
  const act = st?.activation === 1 ? "relu" : "tanh";
  const box = X ? boxOf(X) : null;
  const losses: [number, number][] = [];
  for (let k = 0; k <= i && k < frames.length; k++) if (frames[k].snap.step === "loss" && frames[k].state.epoch != null) losses.push([frames[k].state.epoch!, frames[k].state.loss!]);
  const jump = (sname: string) => {
    const k = findStepBy(frames, i, sname, (x) => x.epoch);
    if (k >= 0) lab.goTo(k);
  };
  const nextEpoch = () => {
    for (let k = i + 1; k < frames.length; k++) if (frames[k].snap.step === "hidden" || frames[k].snap.step === "zero_grad" || frames[k].snap.step === "evaluate") return lab.goTo(k);
    lab.goTo(last);
  };

  return (
    <div className="space-y-4">
      <ReplayToolbar
        lab={lab}
        onSelectStep={jump}
        loopLabel="each epoch"
        extraButtons={
          <Button variant="ghost" onClick={nextEpoch} disabled={!run || i >= last}>
            Next epoch
          </Button>
        }
        status={
          epoch != null && (
            <span>
              epoch {epoch + 1}
              <span className="text-fg-3">/{total}</span>
            </span>
          )
        }
      />
      <RunCallouts lab={lab} />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,11fr)_minmax(0,13fr)]">
        <div className="min-w-0 space-y-3 xl:sticky xl:top-[9.5rem] xl:self-start">
          <CodePanel lab={lab} />
          {run && (
            <Panel title="Presets" collapsible defaultOpen>
              <div className="flex flex-wrap gap-1.5">
                {PRESETS.map((p) => (
                  <Button key={p.label} onClick={() => lab.runWith(p.params)} disabled={lab.running}>
                    {p.label}
                  </Button>
                ))}
              </div>
            </Panel>
          )}
          {run && <OutputPanel run={run} framework={fw} />}
        </div>
        <div className="min-w-0 space-y-4">
          <Panel title={<>Mathematics{stepInfo ? <> · <span className="text-fg">{stepInfo.title}</span></> : null}</>}>
            {frame && run ? (
              <>
                {stepInfo?.summary && <p className="mb-1 text-[13px] text-fg-2">{stepInfo.summary}</p>}
                <MlpInspector frames={frames} i={i} framework={fw} point={point} />
                <ProvenanceKey library={fw === "pytorch"} />
              </>
            ) : (
              <div className="py-6 text-center text-sm text-fg-3">{lab.running ? "Executing Python…" : "Run the script to record snapshots."}</div>
            )}
          </Panel>
          {X && box && model && st?.y && step !== "data" && (
            <Panel title="Network output and hidden units" emphasis={step === "hidden" || step === "output" || step === "forward" || step === "update"}>
              <ProbabilityMap X={X} y={st.y} model={model} act={act} box={box} height={320} ariaLabel={`Network output at snapshot ${i + 1}`} />
              <div className="mt-3">
                <UnitMaps model={model} act={act} box={box} X={X} />
              </div>
              <label className="mt-2 flex items-center gap-1 text-[11.5px] text-fg-3">
                Drawn from the traced parameters of the current forward pass (cells evaluated in your browser). Inspect row
                <input type="number" className="w-16 rounded border border-line bg-surface px-1 font-mono" min={1} max={X.length} value={point + 1} onChange={(e) => setPoint(Math.max(0, Math.min(X.length - 1, Number(e.target.value) - 1)))} />
              </label>
            </Panel>
          )}
          {run && (
            <Panel title="Training loss per epoch" emphasis={step === "loss"}>
              <SeriesPlot series={[{ label: "L(θₜ)", color: "var(--viz-model)", points: losses }]} xLabel="epoch" yLabel="L(θₜ)" current={epoch} xDomain={[0, Math.max(1, total)]} height={190} ariaLabel="Training loss per epoch" />
            </Panel>
          )}
          {frame && <VariablesPanel frame={frame} />}
        </div>
      </div>
    </div>
  );
}

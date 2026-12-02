"use client";

import { useState } from "react";
import { SeriesPlot } from "@/components/plot/SeriesPlot";
import { Button } from "@/components/ui/controls";
import { Panel } from "@/components/ui/primitives";
import { fmt } from "@/lib/format";
import { rates } from "@/lib/ml/metrics";
import { ConfusionTable } from "@/labs/logistic-regression/explorers";
import { ClassPlot, domain2D } from "@/labs/logistic-regression/plots";
import { findStepBy } from "../fold";
import { CodePanel, OfflineNotice, OutputPanel, ProvenanceKey, ReplayToolbar, RunCallouts, VariablesPanel } from "../shell";
import type { LogRegState } from "../types";
import { useCodeLab } from "../useCodeLab";
import { LogRegInspector } from "./LogRegInspector";
import { epochOf, foldLogReg, lossHistory, modelAt, type LFrame } from "./trace";

const FRAMEWORKS = [
  { id: "logreg-numpy", key: "numpy", label: "NumPy", file: "logreg_numpy.py" },
  { id: "logreg-pytorch", key: "pytorch", label: "PyTorch", file: "logreg_pytorch.py" },
  { id: "logreg-sklearn", key: "sklearn", label: "scikit-learn", file: "logreg_sklearn.py" },
] as const;
type FrameworkKey = (typeof FRAMEWORKS)[number]["key"];

const PRESETS: { label: string; title: string; params: Record<string, number>; only?: FrameworkKey[] }[] = [
  { label: "synthetic", title: "dataset = 0", params: { dataset: 0 } },
  { label: "breast cancer", title: "dataset = 1: mean radius and mean texture", params: { dataset: 1 } },
  { label: "lower threshold", title: "threshold = 0.2: more malignant cases found, more false alarms", params: { threshold: 0.2 } },
  { label: "separable, no penalty", title: "class_sep = 6, l2 = 0, 200 epochs: ‖w‖ keeps growing", params: { dataset: 0, class_sep: 6, l2: 0, epochs: 200, learning_rate: 2 }, only: ["numpy", "pytorch"] },
  { label: "30 features", title: "dataset = 1, all_features = 1", params: { dataset: 1, all_features: 1 }, only: ["sklearn"] },
];

export function LogRegCodeLab() {
  const [point, setPoint] = useState(0);
  const lab = useCodeLab<FrameworkKey, LogRegState, LFrame>({ frameworks: FRAMEWORKS, fold: foldLogReg });
  const { fw, run, frames, frame, i, last } = lab;
  if (lab.loadError?.offline) return <OfflineNotice onRetry={lab.retry} />;

  const st = frame?.state;
  const step = frame?.snap.step;
  const stepInfo = lab.meta?.steps.find((s) => s.id === step);
  const t = frame ? epochOf(frame) : null;
  const totalEpochs = frames.filter((f) => f.snap.step === "update").length;
  const model = frame ? modelAt(frame) : null;
  const finalState = frames.at(-1)?.state;
  const Xtr = finalState?.X_train ?? null;
  const Xte = finalState?.X_test ?? null;
  const testShown = step === "test" || step === "check";
  const plotX = Xtr && Xte && testShown ? [...Xtr, ...Xte] : Xtr;
  const plotY = Xtr && Xte && testShown ? [...(finalState?.y_train ?? []), ...(finalState?.y_test ?? [])] : finalState?.y_train ?? [];
  const hollow = plotX?.map((_, k) => k >= (Xtr?.length ?? 0));
  const domain = Xtr && Xte ? domain2D([...Xtr, ...Xte]) : Xtr ? domain2D(Xtr) : null;
  const showModel = step !== "data" && step !== "split" && step !== "scale" && step !== "tensors" && step !== "model";
  const names: [string, string] = finalState?.dataset === 1 ? ["benign", "malignant"] : ["class 0", "class 1"];

  const jumpToStep = (s: string) => {
    const k = findStepBy(frames, i, s, (x) => x.epoch);
    if (k >= 0) lab.goTo(k);
  };
  const nextEpoch = () => {
    for (let k = i + 1; k < frames.length; k++) if (frames[k].snap.step === "forward" || frames[k].snap.step === "evaluate") return lab.goTo(k);
    lab.goTo(last);
  };
  const c = st && st.tp != null && st.fp != null && st.fn != null && st.tn != null ? { tp: st.tp, fp: st.fp, fn: st.fn, tn: st.tn } : null;

  return (
    <div className="space-y-4">
      <ReplayToolbar
        lab={lab}
        onSelectStep={jumpToStep}
        loopLabel="each epoch"
        extraButtons={
          fw !== "sklearn" && (
            <Button variant="ghost" onClick={nextEpoch} disabled={!run || i >= last} title="Jump to the next epoch">
              Next epoch
            </Button>
          )
        }
        status={
          t != null && (
            <span>
              epoch {t + 1}
              <span className="text-fg-3">/{totalEpochs}</span>
            </span>
          )
        }
      />
      <RunCallouts lab={lab} />

      <div className="grid gap-4 xl:grid-cols-[minmax(0,11fr)_minmax(0,13fr)]">
        <div className="min-w-0 space-y-3 xl:sticky xl:top-[9.5rem] xl:self-start">
          <CodePanel lab={lab} />
          {run && lab.vals && (
            <Panel title="Presets" collapsible defaultOpen>
              <div className="flex flex-wrap gap-1.5">
                {PRESETS.filter((p) => !p.only || p.only.includes(fw)).map((p) => (
                  <Button key={p.label} onClick={() => lab.runWith(p.params)} disabled={lab.running} title={p.title}>
                    {p.label}
                  </Button>
                ))}
              </div>
              <p className="mt-2 text-[11.5px] text-fg-3">Each button sets the boxed parameters and runs the script.</p>
            </Panel>
          )}
          {run && <OutputPanel run={run} framework={fw} />}
        </div>

        <div className="min-w-0 space-y-4">
          <Panel title={<>Mathematics{stepInfo ? <> · <span className="text-fg">{stepInfo.title}</span></> : null}</>}>
            {frame && run ? (
              <>
                {stepInfo?.summary && <p className="mb-1 text-[13px] text-fg-2">{stepInfo.summary}</p>}
                <LogRegInspector frame={frame} framework={fw} point={point} />
                <ProvenanceKey library={fw === "sklearn"} />
              </>
            ) : (
              <div className="py-6 text-center text-sm text-fg-3">{lab.running ? "Executing Python…" : "Run the script to record snapshots."}</div>
            )}
          </Panel>

          {plotX && domain && plotX[0]?.length === 2 && (
            <Panel title="Data and decision boundary" emphasis={step === "forward" || step === "update" || step === "fit" || step === "test"}>
              <ClassPlot
                X={plotX}
                y={plotY}
                model={showModel ? model : null}
                threshold={testShown ? (st?.threshold ?? 0.5) : 0.5}
                hollow={hollow}
                domain={domain}
                classNames={names}
                axes={finalState?.dataset === 1 ? ["mean radius (standardized)", "mean texture (standardized)"] : ["x₁ (standardized)", "x₂ (standardized)"]}
                height={360}
                ariaLabel={`Training data and the traced model at snapshot ${i + 1}`}
              />
              <div className="mt-1 flex flex-wrap items-center gap-2 text-[11.5px] text-fg-3">
                <span>
                  Points, w and b are traced from Python; the bands are computed exactly in the browser from them. {testShown ? `Hollow: the ${Xte?.length} test rows; the line is p = ${fmt(st?.threshold, 2)}.` : "Test rows appear at the evaluation step."}
                </span>
                <label className="flex items-center gap-1">
                  inspect training row
                  <input type="number" className="w-16 rounded border border-line bg-surface px-1 font-mono" min={1} max={Xtr?.length ?? 1} value={point + 1} onChange={(e) => setPoint(Math.max(0, Math.min((Xtr?.length ?? 1) - 1, Number(e.target.value) - 1)))} />
                </label>
              </div>
            </Panel>
          )}

          {fw !== "sklearn" && run && (
            <Panel title="Training objective per epoch" emphasis={step === "loss" || step === "evaluate"}>
              <SeriesPlot
                series={[{ label: "L(θₜ)", color: "var(--viz-model)", points: lossHistory(frames, i) }]}
                xLabel="epoch"
                yLabel="L(θₜ)"
                current={t}
                xDomain={[0, Math.max(1, totalEpochs)]}
                yDomain={[0, Math.max(0.1, ...lossHistory(frames, last).map((q) => q[1]))]}
                height={200}
                ariaLabel="Training objective per epoch"
              />
            </Panel>
          )}

          {testShown && c && (
            <Panel title="Test-set confusion matrix">
              <ConfusionTable c={c} classNames={names} />
              <p className="mt-2 font-mono text-[12px] tabular-nums text-fg-2">
                accuracy {fmt(rates(c).accuracy, 3)} · recall {fmt(rates(c).recall, 3)} · precision {fmt(rates(c).precision, 3)}
                {st?.auc != null && <> · AUC {fmt(st.auc, 4)}</>}
              </p>
            </Panel>
          )}

          {frame && <VariablesPanel frame={frame} />}
        </div>
      </div>
    </div>
  );
}

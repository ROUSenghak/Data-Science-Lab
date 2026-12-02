"use client";

import { useMemo, useState } from "react";
import { usePlayback } from "@/components/anim/hooks";
import { PlaybackBar } from "@/components/anim/PlaybackBar";
import { Tex } from "@/components/math/Tex";
import { SeriesPlot } from "@/components/plot/SeriesPlot";
import { Segmented, Slider } from "@/components/ui/controls";
import { Callout } from "@/components/ui/primitives";
import type { SpeedDef } from "@/lib/anim/playback";
import { stratifiedSplit } from "@/lib/data/split";
import { fmt } from "@/lib/format";
import { generateCircles, generateMoons, generateXor } from "@/lib/ml/classification";
import type { ClassData } from "@/lib/ml/logreg";
import { paramCount, train, type Activation } from "@/lib/ml/mlp";
import { boxOf, ProbabilityMap, UnitMaps } from "./plots";

export type MlpData = "xor" | "moons" | "circles";

export function mlpData(kind: MlpData, n: number, noise: number, seed: number): ClassData {
  return kind === "xor" ? generateXor(n, noise + 0.2, seed) : kind === "moons" ? generateMoons(n, noise, seed) : generateCircles(n, noise, seed);
}

/** Stratified 70/30 split of a synthetic set (the features are already on a common scale). */
export function splitData(d: ClassData, seed = 0) {
  const s = stratifiedSplit(d.y, 0.3, seed);
  const pick = (idx: number[]) => ({ X: idx.map((i) => d.X[i]), y: idx.map((i) => d.y[i]) });
  return { train: pick(s.train), test: pick(s.test) };
}

const SPEEDS: Record<"slow" | "normal" | "fast", SpeedDef> = {
  slow: { label: "slow", interval: 500, stride: 1 },
  normal: { label: "normal", interval: 140, stride: 1 },
  fast: { label: "fast", interval: 40, stride: 2 },
};
const SPEED_OPTIONS = (["slow", "normal", "fast"] as const).map((v) => ({ value: v, label: v }));

/**
 * Train a one-hidden-layer network on a held-out split and replay recorded snapshots: the probability
 * map of θ_t, train and test loss, and what every hidden unit computes at θ_t.
 */
export function TrainingExplorer({ defaults = {}, compact = false }: { defaults?: Partial<{ kind: MlpData; H: number; act: Activation; lr: number; epochs: number }>; compact?: boolean }) {
  const [kind, setKind] = useState<MlpData>(defaults.kind ?? "moons");
  const [noise, setNoise] = useState(0.2);
  const [H, setH] = useState(defaults.H ?? 6);
  const [act, setAct] = useState<Activation>(defaults.act ?? "tanh");
  const [lr, setLR] = useState(defaults.lr ?? 1);
  const [epochs, setEpochs] = useState(defaults.epochs ?? 800);
  const [scale, setScale] = useState(1);
  const [seed, setSeed] = useState(2);
  const data = useMemo(() => splitData(mlpData(kind, 200, noise, 1)), [kind, noise]);
  const snaps = useMemo(() => train(data.train, { H, act, lr, epochs, scale, seed, test: data.test }), [data, H, act, lr, epochs, scale, seed]);
  const box = useMemo(() => boxOf([...data.train.X, ...data.test.X]), [data]);
  const pb = usePlayback(snaps.length, { speeds: SPEEDS, initialSpeed: "normal", resetKey: snaps });
  const s = snaps[pb.index];
  const allX = [...data.train.X, ...data.test.X];
  const allY = [...data.train.y, ...data.test.y];
  const hollow = allX.map((_, i) => i >= data.train.X.length);
  const curve = (f: (q: (typeof snaps)[number]) => number | null) => snaps.map((q) => [q.epoch, f(q)] as [number, number | null]);

  return (
    <div className="space-y-3">
      <div className="grid gap-x-5 gap-y-2 sm:grid-cols-2 lg:grid-cols-4">
        <div className="space-y-1">
          <div className="text-[13px] text-fg-2">data</div>
          <Segmented ariaLabel="Dataset" value={kind} onChange={setKind} options={[{ value: "xor", label: "XOR" }, { value: "moons", label: "moons" }, { value: "circles", label: "circles" }]} />
        </div>
        <div className="space-y-1">
          <div className="text-[13px] text-fg-2">activation φ</div>
          <Segmented ariaLabel="Activation" value={act} onChange={setAct} options={[{ value: "tanh", label: "tanh" }, { value: "relu", label: "ReLU" }]} />
        </div>
        <Slider label="hidden units H" value={H} min={1} max={8} step={1} onChange={setH} hint={`${paramCount(2, H)} parameters`} />
        <Slider label={<>learning rate <Tex>\eta</Tex></>} value={lr} min={0.01} max={20} step={0.01} scale="log" onChange={setLR} format={(v) => fmt(v, 2)} />
        {!compact && (
          <>
            <Slider label="epochs" value={epochs} min={50} max={2000} step={50} onChange={setEpochs} />
            <Slider label="init scale" value={scale} min={0} max={8} step={0.1} onChange={setScale} format={(v) => fmt(v, 1)} hint="0 = all-zero start" />
            <Slider label="noise" value={noise} min={0} max={0.6} step={0.05} onChange={setNoise} format={(v) => fmt(v, 2)} />
            <Slider label="init seed" value={seed} min={0} max={20} step={1} onChange={setSeed} />
          </>
        )}
      </div>
      <PlaybackBar pb={pb} speeds={SPEED_OPTIONS} scrubLabel="Epoch" status={`epoch ${s.epoch} / ${epochs}`} />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,0.85fr)]">
        <div className="min-w-0">
          <ProbabilityMap X={allX} y={allY} model={s.model} act={act} box={box} hollow={hollow} ariaLabel={`Network output at epoch ${s.epoch}`} />
          <p className="mt-1 text-[11.5px] text-fg-3">Filled: 140 training points. Hollow: 60 held-out test points (stratified split, never used for training).</p>
        </div>
        <div className="min-w-0 space-y-2">
          <SeriesPlot
            series={[
              { label: "training loss", color: "var(--viz-model)", points: curve((q) => q.loss) },
              { label: "test loss", color: "var(--viz-residual)", points: curve((q) => q.testLoss), dashed: true },
            ]}
            xLabel="epoch"
            yLabel="cross-entropy"
            current={s.epoch}
            xDomain={[0, epochs]}
            height={200}
            ariaLabel="Training and test loss per epoch"
          />
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 font-mono text-[12px] tabular-nums">
            <dt className="font-sans text-fg-3">accuracy</dt>
            <dd>
              train {fmt(100 * s.trainAcc, 1)}% · test {fmt(100 * (s.testAcc ?? 0), 1)}%
            </dd>
            <dt className="font-sans text-fg-3">‖∇L‖</dt>
            <dd>{fmt(s.gradNorm, 4)}</dd>
            {act === "relu" && (
              <>
                <dt className="font-sans text-fg-3">dead units</dt>
                <dd className={s.dead ? "text-bad" : ""}>
                  {s.dead} of {H}
                </dd>
              </>
            )}
          </dl>
        </div>
      </div>
      <div>
        <h4 className="mb-1 text-[13px] font-medium text-fg-2">What the {H} hidden units compute at epoch {s.epoch}</h4>
        <UnitMaps model={s.model} act={act} box={box} X={allX} />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ initialization */

const INIT_SCALES = [0, 0.1, 1, 8];

/** Same data, network and learning rate; only the scale of the initial weights differs. */
export function InitExperiment() {
  const d = useMemo(() => mlpData("moons", 200, 0.2, 1), []);
  const runs = useMemo(() => INIT_SCALES.map((scale) => train(d, { H: 8, act: "tanh", lr: 1, epochs: 600, scale, seed: 2, every: 5 })), [d]);
  const colors = ["var(--viz-axis)", "var(--viz-run-1)", "var(--viz-model)", "var(--viz-residual)"];
  const at = (k: number, e: number) => runs[k].find((s) => s.epoch === e)!;
  return (
    <div className="space-y-3">
      <SeriesPlot
        series={runs.map((r, k) => ({ label: `scale ${INIT_SCALES[k]}`, color: colors[k], points: r.map((s) => [s.epoch, s.loss] as [number, number]) }))}
        xLabel="epoch"
        yLabel="training loss"
        log
        height={260}
        ariaLabel="Training loss for four initialization scales"
        digits={4}
      />
      <div className="overflow-x-auto">
        <table className="w-full text-left text-[13px] tabular-nums">
          <thead className="border-b border-line text-[11.5px] text-fg-3">
            <tr>
              {["init scale", "loss at epoch 0", "epoch 100", "epoch 300", "epoch 600", "accuracy at 600"].map((h) => (
                <th key={h} className="py-1 pr-3 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line font-mono">
            {runs.map((r, k) => (
              <tr key={k}>
                <td className="py-1 pr-3">{INIT_SCALES[k]}</td>
                {[0, 100, 300, 600].map((e) => (
                  <td key={e} className="py-1 pr-3">
                    {fmt(at(k, e).loss, 3)}
                  </td>
                ))}
                <td className="py-1 pr-3">{fmt(100 * at(k, 600).trainAcc, 1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Callout title="Three different failures, one working range">
        <b>0:</b> every hidden unit starts identical and receives the same gradient (here exactly zero, because w₂ = 0 and tanh(0) = 0), so the loss stays at log 2 = {fmt(at(0, 600).loss, 4)}. <b>0.1:</b> the network starts near a saddle point where all units are almost linear; the loss sits at {fmt(at(1, 100).loss, 3)} from epoch 100 to {fmt(at(1, 300).loss, 3)} at epoch 300 before it escapes. <b>8:</b> units start saturated (tanh near ±1) and confidently wrong, so the first loss is {fmt(at(3, 0).loss, 2)}; on this small problem it recovers. <b>1</b> (variance ∝ 1/fan-in) trains steadily from the start.
      </Callout>
      <p className="text-[12px] text-fg-3">Moons, 200 points, 8 tanh units, η = 1, full-batch gradient descent, same seeds; only the scale differs. Computed in your browser.</p>
    </div>
  );
}

/* ------------------------------------------------------------------ dead ReLUs */

/** ReLU network trained with a moderate and a large learning rate: the large one kills units. */
export function DeadReluExperiment() {
  const [lr, setLR] = useState(12);
  const d = useMemo(() => mlpData("moons", 200, 0.2, 1), []);
  const base = useMemo(() => train(d, { H: 8, act: "relu", lr: 3, epochs: 300, scale: 1, seed: 1, every: 2 }), [d]);
  const big = useMemo(() => train(d, { H: 8, act: "relu", lr, epochs: 300, scale: 1, seed: 1, every: 2 }), [d, lr]);
  const last = big.at(-1)!;
  const firstDead = big.find((s) => s.dead > 0);
  const box = useMemo(() => boxOf(d.X), [d]);
  return (
    <div className="space-y-3">
      <Slider label={<>learning rate <Tex>\eta</Tex> of the second run</>} value={lr} min={1} max={30} step={0.5} onChange={setLR} format={(v) => fmt(v, 1)} />
      <div className="grid gap-4 lg:grid-cols-2">
        <SeriesPlot
          series={[
            { label: "η = 3", color: "var(--viz-model)", points: base.map((s) => [s.epoch, s.dead] as [number, number]) },
            { label: `η = ${fmt(lr, 1)}`, color: "var(--viz-residual)", points: big.map((s) => [s.epoch, s.dead] as [number, number]) },
          ]}
          xLabel="epoch"
          yLabel="dead units (of 8)"
          includeZero
          yDomain={[0, 8]}
          height={220}
          ariaLabel="Number of dead ReLU units per epoch"
        />
        <SeriesPlot
          series={[
            { label: "η = 3", color: "var(--viz-model)", points: base.map((s) => [s.epoch, s.loss] as [number, number]) },
            { label: `η = ${fmt(lr, 1)}`, color: "var(--viz-residual)", points: big.map((s) => [s.epoch, s.loss] as [number, number]) },
          ]}
          xLabel="epoch"
          yLabel="training loss"
          log
          height={220}
          ariaLabel="Training loss per epoch for both learning rates"
        />
      </div>
      <Callout tone={last.dead ? "warn" : "note"} title={last.dead ? `${last.dead} of 8 units died` : "No unit died at this learning rate"}>
        {last.dead ? (
          <>
            A unit whose pre-activation is ≤ 0 on every training point outputs 0 everywhere and has ReLU′ = 0, so its gradient is exactly zero and no later step can revive it. With η = {fmt(lr, 1)} the first unit died at epoch {firstDead?.epoch}; after 300 epochs the loss is {fmt(last.loss, 3)}, against {fmt(base.at(-1)!.loss, 3)} with η = 3, which keeps all 8.
          </>
        ) : (
          <>With η = {fmt(lr, 1)} every unit stays active on some points. Increase η: large early steps can push a unit&apos;s bias so far that it is inactive everywhere.</>
        )}
      </Callout>
      <div>
        <h4 className="mb-1 text-[13px] font-medium text-fg-2">Hidden units after 300 epochs with η = {fmt(lr, 1)}</h4>
        <UnitMaps model={last.model} act="relu" box={box} X={d.X} />
      </div>
    </div>
  );
}

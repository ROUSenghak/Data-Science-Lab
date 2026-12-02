"use client";

import { useMemo, useState } from "react";
import { usePlayback } from "@/components/anim/hooks";
import { PlaybackBar } from "@/components/anim/PlaybackBar";
import { Tex, TexBlock } from "@/components/math/Tex";
import { SeriesPlot } from "@/components/plot/SeriesPlot";
import { Button, Segmented, Slider } from "@/components/ui/controls";
import type { SpeedDef } from "@/lib/anim/playback";
import { fmt, texNum } from "@/lib/format";
import { finalModel, gradientDescent, loss, newton, sigmoid, type ClassData, type LogReg } from "@/lib/ml/logreg";
import { auc, brier, calibration, confusion, rates, rocCurve } from "@/lib/ml/metrics";
import { CalibrationPlot, ClassPlot, ClassSwatch, domain2D, RocPlot, SigmoidPlot } from "./plots";

/* ------------------------------------------------------------------ sigmoid and log-odds on one feature */

/**
 * p = σ(w(x − x₀)) on one real feature. The learner sets the steepness w and the midpoint x₀ (where
 * p = ½); b = −w·x₀. "Fit" jumps to the maximum-likelihood parameters (Newton, computed here).
 */
export function SigmoidExplorer({ x, y, xLabel, classNames }: { x: number[]; y: number[]; xLabel: string; classNames: [string, string] }) {
  const data = useMemo<ClassData>(() => ({ X: x.map((v) => [v]), y }), [x, y]);
  const mle = useMemo(() => newton(data).model, [data]);
  const [w, setW] = useState(0.5);
  const [x0, setX0] = useState(Math.round((x.reduce((a, v) => a + v, 0) / x.length) * 10) / 10);
  const [mode, setMode] = useState<"probability" | "log-odds">("probability");
  const b = -w * x0;
  const L = loss(data, { w: [w], b });
  const Lstar = loss(data, mle);
  const [lo, hi] = [Math.min(...x), Math.max(...x)];

  return (
    <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_220px]">
      <div className="min-w-0">
        <SigmoidPlot x={x} y={y} w={w} b={b} mode={mode} xLabel={xLabel} classNames={classNames} />
      </div>
      <div className="space-y-3 text-[13px]">
        <Segmented ariaLabel="Vertical axis" value={mode} onChange={setMode} options={[{ value: "probability", label: "probability" }, { value: "log-odds", label: "log-odds" }]} />
        <Slider label={<>steepness <Tex>w</Tex></>} value={w} min={0} max={3} step={0.01} onChange={setW} format={(v) => fmt(v, 2)} />
        <Slider label={<>midpoint <Tex>{"x_0 = -b/w"}</Tex></>} value={x0} min={Math.floor(lo)} max={Math.ceil(hi)} step={0.1} onChange={setX0} format={(v) => fmt(v, 1)} />
        <Button onClick={() => {
          setW(Math.round(mle.w[0] * 100) / 100);
          setX0(Math.round((-mle.b / mle.w[0]) * 10) / 10);
        }}>Fit (maximum likelihood)</Button>
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 border-t border-line pt-2 font-mono text-[12px] tabular-nums">
          <dt className="font-sans text-fg-3">b = −w x₀</dt>
          <dd>{fmt(b, 3)}</dd>
          <dt className="font-sans text-fg-3">L(w, b)</dt>
          <dd>{fmt(L, 4)}</dd>
          <dt className="font-sans text-fg-3">minimum L*</dt>
          <dd>{fmt(Lstar, 4)}</dd>
          <dt className="font-sans text-fg-3">fitted w*, b*</dt>
          <dd>
            {fmt(mle.w[0], 3)}, {fmt(mle.b, 2)}
          </dd>
        </dl>
        <p className="text-[12px] leading-snug text-fg-3">
          On the log-odds axis the model is a straight line. Each step of 1 in <Tex>x</Tex> multiplies the odds <Tex>{"p/(1-p)"}</Tex> by <Tex>{`e^{w} = ${texNum(Math.exp(w), 2)}`}</Tex>.
        </p>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ why not squared error */

/**
 * Gradient of the per-sample loss with respect to the logit z, for a positive sample (y = 1):
 * cross-entropy gives 1 − σ(z); squared error on the probability gives 2(1 − σ(z))²σ(z), which
 * vanishes when the model is confidently wrong (z ≪ 0).
 */
export function LossGradientComparison() {
  const zs = Array.from({ length: 65 }, (_, k) => -8 + k * 0.25);
  const series = [
    { label: "cross-entropy: |∂ℓ/∂z| = 1 − σ(z)", color: "var(--viz-model)", points: zs.map((z) => [z, 1 - sigmoid(z)] as [number, number]) },
    { label: "squared error (σ(z) − 1)²: |∂ℓ/∂z| = 2(1 − σ)²σ", color: "var(--viz-residual)", points: zs.map((z) => [z, 2 * (1 - sigmoid(z)) ** 2 * sigmoid(z)] as [number, number]), dashed: true },
  ];
  return <SeriesPlot series={series} xLabel="logit z of a positive sample (y = 1)" yLabel="|∂ℓ/∂z|" includeZero height={240} ariaLabel="Gradient magnitude of cross-entropy and of squared error for a positive sample" digits={4} />;
}

/* ------------------------------------------------------------------ decision boundary during gradient descent */

const SPEEDS: Record<"slow" | "normal" | "fast", SpeedDef> = {
  slow: { label: "slow", interval: 700, stride: 1 },
  normal: { label: "normal", interval: 220, stride: 1 },
  fast: { label: "fast", interval: 50, stride: 3 },
};
const SPEED_OPTIONS = (["slow", "normal", "fast"] as const).map((v) => ({ value: v, label: v }));

/**
 * Full-batch gradient descent on 2-D data, replayed epoch by epoch: the probability bands and the
 * decision line of θ_t, the loss curve with the optimum L* (Newton, same λ), and θ_t, ∇L(θ_t).
 */
export function BoundaryExplorer({ data, truth, defaults = {} }: { data: ClassData; truth?: LogReg | null; defaults?: { lr?: number; epochs?: number; lambda?: number } }) {
  const [lr, setLR] = useState(defaults.lr ?? 0.5);
  const [epochs, setEpochs] = useState(defaults.epochs ?? 80);
  const [lambda, setLambda] = useState(defaults.lambda ?? 0);
  const steps = useMemo(() => gradientDescent(data, { lr, epochs, lambda }), [data, lr, epochs, lambda]);
  const opt = useMemo(() => newton(data, { lambda, maxIter: 200 }), [data, lambda]);
  const domain = useMemo(() => domain2D(data.X), [data]);
  const pb = usePlayback(steps.length + 1, { speeds: SPEEDS, initialSpeed: "normal", resetKey: steps });

  const t = pb.index;
  const done = t >= steps.length;
  const m: LogReg = done ? finalModel(steps) : { w: steps[t].w, b: steps[t].b };
  const Lt = done ? loss(data, m, lambda) : steps[t].loss;
  const grad = done ? null : steps[t];
  // A minimizer exists when λ > 0 or the classes overlap; on separable data without λ, Newton's iterates run off.
  const hasMin = lambda > 0 || Math.hypot(...opt.model.w) < 50;
  const curve = steps.map((s) => [s.epoch, s.loss] as [number, number]).concat([[steps.length, loss(data, finalModel(steps), lambda)]]);

  return (
    <div className="space-y-3">
      <div className="grid gap-x-5 gap-y-2 sm:grid-cols-3">
        <Slider label={<>learning rate <Tex>\eta</Tex></>} value={lr} min={0.01} max={8} step={0.01} scale="log" onChange={setLR} format={(v) => fmt(v, 3)} />
        <Slider label="epochs T" value={epochs} min={5} max={400} step={5} onChange={setEpochs} />
        <Slider label={<>L2 penalty <Tex>\lambda</Tex></>} value={lambda} min={0} max={0.5} step={0.005} onChange={setLambda} format={(v) => fmt(v, 3)} />
      </div>
      <PlaybackBar pb={pb} speeds={SPEED_OPTIONS} scrubLabel="Epoch" status={done ? `θ_T after ${steps.length} epochs` : `epoch ${t} / ${steps.length}`} />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,0.9fr)]">
        <div className="min-w-0">
          <ClassPlot X={data.X} y={data.y} model={m} truth={truth} domain={domain} height={340} ariaLabel={`Data, probability bands and decision line at epoch ${t}`} />
        </div>
        <div className="min-w-0 space-y-2">
          <SeriesPlot
            series={[{ label: "training loss L(θₜ)", color: "var(--viz-model)", points: curve }]}
            refs={hasMin ? [{ label: "L* (Newton)", value: loss(data, opt.model, lambda), color: "var(--viz-alt)" }] : []}
            xLabel="epoch"
            yLabel="L(θₜ)"
            current={t}
            xDomain={[0, steps.length]}
            height={200}
            ariaLabel="Training loss per epoch"
          />
          <TexBlock>{`\\begin{aligned}\\mathbf w_{${t}} &= (${texNum(m.w[0], 3)},\\ ${texNum(m.w[1], 3)}),\\quad b_{${t}} = ${texNum(m.b, 3)},\\quad \\lVert\\mathbf w\\rVert = ${texNum(Math.hypot(...m.w), 3)} \\\\ L &= ${texNum(Lt, 4)}${grad ? `,\\quad \\nabla L = (${texNum(grad.dw[0], 3)},\\ ${texNum(grad.dw[1], 3)},\\ ${texNum(grad.db, 3)})` : ""}\\end{aligned}`}</TexBlock>
          <p className="text-[12px] text-fg-3">
            {hasMin ? (
              <>
                Newton&apos;s method reaches the minimum in {opt.iterations} iterations: <Tex>{`L^* = ${texNum(loss(data, opt.model, lambda), 4)}`}</Tex>. Gradient descent is {fmt(Lt - loss(data, opt.model, lambda), 2)} above it at this epoch.
              </>
            ) : (
              <>The classes are separable and λ = 0: no minimizer exists. The loss can approach 0 only as ‖w‖ → ∞, so the bands keep narrowing.</>
            )}
          </p>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ threshold, ROC, calibration */

export function ConfusionTable({ c, classNames }: { c: ReturnType<typeof confusion>; classNames: [string, string] }) {
  const cell = "px-3 py-1.5 text-center font-mono tabular-nums";
  return (
    <table className="text-[12.5px]">
      <thead className="text-[11.5px] text-fg-3">
        <tr>
          <th className="pr-2 text-left font-normal" />
          <th className="px-3 font-normal">predicted {classNames[0]}</th>
          <th className="px-3 font-normal">predicted {classNames[1]}</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-line">
        <tr>
          <th className="pr-2 text-left font-normal text-fg-2">
            <ClassSwatch c={0} /> actual {classNames[0]}
          </th>
          <td className={cell}>TN {c.tn}</td>
          <td className={`${cell} text-warn`}>FP {c.fp}</td>
        </tr>
        <tr>
          <th className="pr-2 text-left font-normal text-fg-2">
            <ClassSwatch c={1} /> actual {classNames[1]}
          </th>
          <td className={`${cell} text-bad`}>FN {c.fn}</td>
          <td className={cell}>TP {c.tp}</td>
        </tr>
      </tbody>
    </table>
  );
}

/**
 * The threshold as a decision: confusion matrix and rates at t, the ROC curve with the operating
 * point, and the reliability diagram. All from held-out labels `y` and predicted probabilities `p`.
 */
export function ThresholdExplorer({ y, p, classNames, defaultThreshold = 0.5 }: { y: number[]; p: number[]; classNames: [string, string]; defaultThreshold?: number }) {
  const [t, setT] = useState(defaultThreshold);
  const [view, setView] = useState<"roc" | "calibration">("roc");
  const roc = useMemo(() => rocCurve(y, p), [y, p]);
  const bins = useMemo(() => calibration(y, p, 10), [y, p]);
  const c = confusion(y, p, t);
  const r = rates(c);
  const pct = (v: number | null) => (v == null ? "undefined" : `${fmt(100 * v, 1)}%`);
  const pos = y.filter((v) => v === 1).length;

  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <div className="min-w-0 space-y-3">
        <Slider label={<>threshold <Tex>t</Tex>: predict {classNames[1]} when <Tex>{"p \\ge t"}</Tex></>} value={t} min={0.01} max={0.99} step={0.01} onChange={setT} format={(v) => fmt(v, 2)} />
        <ConfusionTable c={c} classNames={classNames} />
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[12.5px]">
          <dt className="text-fg-3">accuracy</dt>
          <dd className="font-mono tabular-nums">{pct(r.accuracy)}</dd>
          <dt className="text-fg-3">recall (sensitivity)</dt>
          <dd className="font-mono tabular-nums">
            {pct(r.recall)} <span className="font-sans text-fg-3">of {pos} {classNames[1]} found</span>
          </dd>
          <dt className="text-fg-3">precision</dt>
          <dd className="font-mono tabular-nums">{pct(r.precision)}</dd>
          <dt className="text-fg-3">specificity</dt>
          <dd className="font-mono tabular-nums">{pct(r.specificity)}</dd>
          <dt className="text-fg-3">balanced accuracy</dt>
          <dd className="font-mono tabular-nums">{pct(r.balancedAccuracy)}</dd>
          <dt className="text-fg-3">threshold-free</dt>
          <dd className="font-mono tabular-nums">
            AUC {fmt(auc(roc), 3)} · Brier {fmt(brier(y, p), 3)}
          </dd>
        </dl>
        <p className="text-[12px] leading-snug text-fg-3">
          {y.length} held-out rows. Lowering <Tex>t</Tex> trades false positives for fewer missed {classNames[1]} cases; the model and its probabilities do not change, only the decision does.
        </p>
      </div>
      <div className="min-w-0">
        <div className="mb-1">
          <Segmented ariaLabel="Diagnostic plot" value={view} onChange={setView} options={[{ value: "roc", label: "ROC curve" }, { value: "calibration", label: "calibration" }]} />
        </div>
        {view === "roc" ? <RocPlot roc={roc} point={r.fpr != null && r.recall != null ? { fpr: r.fpr, tpr: r.recall } : null} /> : <CalibrationPlot bins={bins} />}
      </div>
    </div>
  );
}

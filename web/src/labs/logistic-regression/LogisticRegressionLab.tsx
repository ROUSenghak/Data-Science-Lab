"use client";

import { useMemo, useState } from "react";
import { DatasetCard } from "@/components/data/DatasetCard";
import { Tex } from "@/components/math/Tex";
import { SeriesPlot } from "@/components/plot/SeriesPlot";
import { Segmented, Slider, Toggle } from "@/components/ui/controls";
import { Callout, ExecutionBadge, Expand, SectionHeading } from "@/components/ui/primitives";
import { BREAST_CANCER, breastCancer } from "@/lib/data/real";
import { prepareSplit } from "@/lib/data/split";
import { logregSyntheticSpec } from "@/lib/data/synthetic";
import { fmt } from "@/lib/format";
import { gaussianBayes, generateGaussian, generateSeparable, generateXor, withProduct } from "@/lib/ml/classification";
import { gradientDescent, newton, predictProba, sigmoid, type ClassData, type LogReg, type Pt } from "@/lib/ml/logreg";
import { confusion, rates } from "@/lib/ml/metrics";
import { BoundaryExplorer, ThresholdExplorer } from "./explorers";
import { ClassPlot, domain2D } from "./plots";
import { breastCancerFits } from "./realData";

const BC_NAMES: [string, string] = ["benign", "malignant"];

export function LogisticRegressionLab() {
  const [n, setN] = useState(160);
  const [sep, setSep] = useState(2.5);
  const [seed, setSeed] = useState(4);
  const cfg = useMemo(() => ({ n, separation: sep, positiveFraction: 0.5, seed }), [n, sep, seed]);
  const data = useMemo(() => generateGaussian(cfg), [cfg]);
  const truth = useMemo(() => gaussianBayes(cfg), [cfg]);

  return (
    <div className="grid gap-8 lg:grid-cols-[240px_minmax(0,1fr)]">
      <aside className="lg:sticky lg:top-20 lg:self-start">
        <div className="space-y-4 rounded-lg border border-line bg-surface p-4">
          <div>
            <h2 className="text-sm font-semibold">Synthetic data (section 1)</h2>
            <p className="mt-0.5 text-[12px] leading-snug text-fg-3">
              Two Gaussian classes, <Tex>{"x\\mid y \\sim \\mathcal N(\\pm\\tfrac s2\\mathbf u, I)"}</Tex>. Logistic regression is the correct model here.
            </p>
          </div>
          <Slider label="samples n" value={n} min={20} max={400} step={10} onChange={setN} />
          <Slider label="class separation s" value={sep} min={0} max={6} step={0.1} onChange={setSep} format={(v) => fmt(v, 1)} hint="distance between the class means" />
          <Slider label="random seed" value={seed} min={0} max={99} step={1} onChange={setSeed} />
          <ExecutionBadge kind="browser" />
        </div>
      </aside>

      <div className="min-w-0">
        <Expand title={<>About this dataset: two Gaussian classes, n = {n}, seed {seed}</>}>
          <DatasetCard spec={logregSyntheticSpec({ kind: "gaussian", ...cfg })} columns={["x₁", "x₂", "y"]} rows={data.X.map((x, i) => [x[0], x[1], data.y[i]])} />
        </Expand>

        <SectionHeading id="boundary" kicker="1">
          Decision boundary and gradient descent
        </SectionHeading>
        <p className="mb-4 max-w-2xl text-[15px] text-fg-2">
          Play the run and watch the decision line rotate into place while the probability bands sharpen. The dashed line is the boundary of the model that generated the data. Try a large η, then λ &gt; 0, then a large separation with λ = 0.
        </p>
        <BoundaryExplorer data={data} truth={truth} />

        <SectionHeading id="real-data" kicker="2">
          Real data: thresholds, ROC and calibration
        </SectionHeading>
        <p className="mb-4 max-w-2xl text-[15px] text-fg-2">
          Breast Cancer Wisconsin: 569 tumours, 30 features. Split once, scale with the training rows, fit, then choose a threshold on held-out data. This section ignores the controls on the left.
        </p>
        <RealDataSection />

        <SectionHeading id="failure-cases" kicker="3">
          Failure cases
        </SectionHeading>
        <FailureCases />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ real data */

function RealDataSection() {
  const fits = useMemo(() => breastCancerFits(), []);
  const all = useMemo(() => breastCancer(), []);
  const [which, setWhich] = useState<"0" | "1">("1");
  const two = fits[0];
  const f = fits[Number(which)];
  const s = two.split;
  const trPos = s.train.y.filter((v) => v === 1).length;
  const tePos = s.test.y.filter((v) => v === 1).length;
  const X2 = [...s.train.X, ...s.test.X];
  const y2 = [...s.train.y, ...s.test.y];
  const hollow = X2.map((_, i) => i >= s.train.X.length);

  return (
    <div className="space-y-6">
      <DatasetCard spec={all.spec} columns={[...BREAST_CANCER.feature_names, "y (malignant)"]} rows={all.X.map((r, i) => [...r, all.y[i]])} />
      <div className="prose-lab text-[14.5px]">
        <p>
          <b>Split and preprocessing.</b> A stratified split with seed 0 puts {s.train.y.length} tumours ({trPos} malignant) in training and {s.test.y.length} ({tePos} malignant) in the test set. The scaler&apos;s 30 means and standard deviations come from the training rows only:
        </p>
      </div>
      <div className="overflow-x-auto text-[14px]">
        <Tex>{`X_{\\text{train}} \\in \\mathbb R^{${s.train.y.length}\\times 30},\\quad X_{\\text{test}} \\in \\mathbb R^{${s.test.y.length}\\times 30},\\quad \\mathbf w \\in \\mathbb R^{30},\\ b \\in \\mathbb R,\\quad \\boldsymbol\\mu,\\ \\boldsymbol\\sigma \\in \\mathbb R^{30}\\ \\text{(training rows)}`}</Tex>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-[13px] tabular-nums">
          <caption className="mb-1 text-left text-[12.5px] text-fg-3">Fits on the same split. Penalty C = 1 (scikit-learn&apos;s default, λ = 1/(C·n)); all metrics on the {s.test.y.length} test tumours at t = 0.5.</caption>
          <thead className="border-b border-line text-[11.5px] text-fg-3">
            <tr>
              {["model", "Newton iterations", "‖w‖", "train loss", "test log-loss", "accuracy", "recall", "AUC", "Brier"].map((h) => (
                <th key={h} className="py-1.5 pr-3 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line font-mono">
            {fits.map((x, k) => (
              <tr key={x.label} className={k === 2 ? "text-warn" : "text-fg"}>
                <td className="py-1.5 pr-3 font-sans">{x.label}</td>
                <td className="py-1.5 pr-3">{x.iterations}</td>
                <td className="py-1.5 pr-3">{fmt(Math.hypot(...x.model.w), 2)}</td>
                <td className="py-1.5 pr-3">{fmt(x.trainLoss, 3)}</td>
                <td className="py-1.5 pr-3">{fmt(x.testLogLoss, 3)}</td>
                <td className="py-1.5 pr-3">{fmt(x.accuracy, 3)}</td>
                <td className="py-1.5 pr-3">{fmt(x.recall, 3)}</td>
                <td className="py-1.5 pr-3">{fmt(x.auc, 4)}</td>
                <td className="py-1.5 pr-3">{fmt(x.brier, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Callout tone="warn" title="The last row: separable training data without a penalty">
        In 30 dimensions the {s.train.y.length} training tumours can be split perfectly by a hyperplane, so the unpenalized loss has no minimizer: it decreases towards 0 as ‖w‖ grows. Newton stopped at ‖w‖ = {fmt(Math.hypot(...fits[2].model.w), 0)} when the gradient underflowed (this value depends only on when the solver stops). The probabilities become nearly 0 or 1, and every confident mistake on the test set costs a large log-loss: {fmt(fits[2].testLogLoss, 2)} instead of {fmt(fits[1].testLogLoss, 3)}.
      </Callout>

      <div>
        <h3 className="mb-2 font-serif text-lg font-semibold">Two features in the plane</h3>
        <ClassPlot
          X={X2}
          y={y2}
          model={two.model}
          hollow={hollow}
          domain={domain2D(X2)}
          axes={["mean radius (standardized)", "mean texture (standardized)"]}
          classNames={BC_NAMES}
          height={360}
          ariaLabel="Breast cancer data: mean radius and mean texture, with the fitted probability bands"
        />
        <p className="mt-1 text-[12px] text-fg-3">Filled: training rows (used for the fit). Hollow: test rows (used only for the metrics). Both are standardized with the training statistics.</p>
      </div>

      <div>
        <h3 className="mb-2 flex flex-wrap items-center gap-3 font-serif text-lg font-semibold">
          Choose a threshold
          <Segmented ariaLabel="Model" value={which} onChange={setWhich} options={[{ value: "0", label: "2 features" }, { value: "1", label: "30 features" }]} />
        </h3>
        <ThresholdExplorer key={which} y={f.split.test.y} p={f.testP} classNames={BC_NAMES} />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ failure cases */

type Failure = "nonlinear" | "imbalance" | "separable";

function FailureCases() {
  const [kind, setKind] = useState<Failure>("nonlinear");
  return (
    <div className="space-y-4">
      <Segmented
        ariaLabel="Failure case"
        value={kind}
        onChange={setKind}
        options={[
          { value: "nonlinear", label: "nonlinear boundary (XOR)" },
          { value: "imbalance", label: "class imbalance" },
          { value: "separable", label: "separable, no penalty" },
        ]}
      />
      {kind === "nonlinear" && <XorCase />}
      {kind === "imbalance" && <ImbalanceCase />}
      {kind === "separable" && <SeparableCase />}
    </div>
  );
}

const accuracy = (d: ClassData, m: LogReg) => rates(confusion(d.y, predictProba(d.X, m), 0.5)).accuracy;

/** Boundary w₁x₁ + w₂x₂ + w₃x₁x₂ + b = 0, i.e. x₂ = −(b + w₁x₁)/(w₂ + w₃x₁), split at the asymptote. */
function productBoundary(m: LogReg, lo: number, hi: number): Pt[][] {
  const [w1, w2, w3] = m.w;
  const out: Pt[][] = [];
  let cur: Pt[] = [];
  for (let k = 0; k <= 600; k++) {
    const x1 = lo + ((hi - lo) * k) / 600;
    const den = w2 + w3 * x1;
    if (cur.length && Math.sign(den) !== Math.sign(w2 + w3 * (lo + ((hi - lo) * (k - 1)) / 600))) {
      out.push(cur);
      cur = [];
    }
    cur.push([x1, -(m.b + w1 * x1) / den]);
  }
  if (cur.length) out.push(cur);
  return out;
}

function XorCase() {
  const [product, setProduct] = useState(false);
  const d = useMemo(() => generateXor(200, 0.6, 3), []);
  const lin = useMemo(() => newton(d, { lambda: 1e-3 }).model, [d]);
  const dp = useMemo(() => withProduct(d), [d]);
  const prod = useMemo(() => newton(dp, { lambda: 1e-3 }).model, [dp]);
  const domain = useMemo(() => domain2D(d.X), [d]);
  return (
    <div className="space-y-3">
      <Toggle label="Add the feature x₁·x₂" hint="the model stays linear in its parameters; the boundary in (x₁, x₂) becomes a hyperbola" checked={product} onChange={setProduct} />
      <ClassPlot
        X={d.X}
        y={d.y}
        model={product ? null : lin}
        curve={product ? productBoundary(prod, domain.lo[0] - 1, domain.hi[0] + 1) : undefined}
        curveLabel="decision boundary with x₁x₂ (p = ½)"
        domain={domain}
        height={340}
        ariaLabel="XOR data with the linear model or the model with a product feature"
      />
      <Callout tone={product ? "note" : "warn"} title={product ? "One engineered feature fixes it" : "No line separates XOR"}>
        {product ? (
          <>
            With <Tex>{"x_3 = x_1x_2"}</Tex> the classes are separated by the sign of <Tex>{"x_1x_2"}</Tex>, and training accuracy is {fmt(100 * accuracy(dp, prod), 1)}%. Here the right feature was easy to guess; a neural network learns such features from data (next topic).
          </>
        ) : (
          <>
            Every line leaves two opposite quadrants on the wrong side. The best linear fit reaches {fmt(100 * accuracy(d, lin), 1)}% training accuracy (chance is 50%) and its probabilities stay near ½ everywhere: ‖w‖ = {fmt(Math.hypot(...lin.w), 3)}.
          </>
        )}
      </Callout>
      <Expand title="About this dataset">
        <DatasetCard spec={logregSyntheticSpec({ kind: "xor", n: 200, spread: 0.6, seed: 3 })} columns={["x₁", "x₂", "y"]} rows={d.X.map((x, i) => [x[0], x[1], d.y[i]])} />
      </Expand>
    </div>
  );
}

function ImbalanceCase() {
  const [frac, setFrac] = useState(0.05);
  const d = useMemo(() => generateGaussian({ n: 1000, separation: 2, positiveFraction: frac, seed: 2 }), [frac]);
  const split = useMemo(() => prepareSplit(d.X, d.y, { testFraction: 0.3, seed: 0 }), [d]);
  const fit = useMemo(() => newton(split.train, { lambda: 1e-3 }).model, [split]);
  const p = useMemo(() => predictProba(split.test.X, fit), [split, fit]);
  const r = rates(confusion(split.test.y, p, 0.5));
  const negFrac = split.test.y.filter((v) => v === 0).length / split.test.y.length;
  return (
    <div className="space-y-3">
      <Slider label="fraction of class 1 (positives)" value={frac} min={0.02} max={0.5} step={0.01} onChange={setFrac} format={(v) => `${fmt(100 * v, 0)}%`} />
      <Callout tone="warn" title="The accuracy paradox">
        Predicting class 0 for every test row scores {fmt(100 * negFrac, 1)}% accuracy and finds no positive. The fitted model at t = 0.5 scores {fmt(100 * r.accuracy, 1)}% accuracy, but its recall is only {r.recall == null ? "undefined" : `${fmt(100 * r.recall, 1)}%`}: the intercept absorbs the prior, so few points reach p ≥ ½. Lower the threshold below and compare recall and balanced accuracy, or look at the ROC curve, which does not depend on the class proportions.
      </Callout>
      <ThresholdExplorer key={frac} y={split.test.y} p={p} classNames={["class 0", "class 1"]} />
      <p className="text-[12px] text-fg-3">
        n = 1000, separation 2, stratified 70/30 split (seed 0), fit with λ = 0.001 on the training rows; metrics on the {split.test.y.length} test rows.
      </p>
    </div>
  );
}

function SeparableCase() {
  const [lambda, setLambda] = useState(0.01);
  const d = useMemo(() => generateSeparable(60, 0.3, 5), []);
  const runs = useMemo(() => [0, lambda].map((l) => gradientDescent(d, { lr: 1, epochs: 3000, lambda: l })), [d, lambda]);
  const norm = (k: number) => runs[k].filter((_, t) => t % 20 === 0 || t === runs[k].length - 1).map((s) => [s.epoch, Math.hypot(...s.wNext)] as [number, number | null]);
  const last = runs[0][runs[0].length - 1];
  const m0 = { w: last.wNext, b: last.bNext };
  // distance of the most confident training prediction from certainty (from the logits, so it does not round to 0)
  const gap = Math.min(...d.X.map((x) => sigmoid(-Math.abs(x[0] * m0.w[0] + x[1] * m0.w[1] + m0.b))));
  return (
    <div className="space-y-3">
      <Slider label={<>L2 penalty <Tex>\lambda</Tex> of the second run</>} value={lambda} min={0.001} max={0.2} step={0.001} onChange={setLambda} format={(v) => fmt(v, 3)} />
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="min-w-0">
          <SeriesPlot
            series={[
              { label: "λ = 0", color: "var(--viz-residual)", points: norm(0) },
              { label: `λ = ${fmt(lambda, 3)}`, color: "var(--viz-model)", points: norm(1) },
            ]}
            xLabel="epoch"
            yLabel="‖w‖"
            height={300}
            ariaLabel="Norm of the weights over 3000 epochs of gradient descent"
            digits={3}
          />
        </div>
        <div className="min-w-0">
          <ClassPlot X={d.X} y={d.y} model={m0} domain={domain2D(d.X)} height={300} ariaLabel="Separable data with the unpenalized model after 3000 epochs" />
        </div>
      </div>
      <Callout tone="warn" title="‖w‖ never stops growing">
        The data are separable, so scaling up any separating (w, b) lowers the loss towards 0. Without a penalty the minimum is not attained: after 3000 epochs (η = 1) ‖w‖ = {fmt(Math.hypot(...m0.w), 2)} and still rising (roughly like log t), and the most confident training prediction is within {fmt(gap, 2)} of certainty. The penalty (λ/2)‖w‖² makes the loss strictly convex, so it has a unique minimizer and ‖w‖ levels off. Right: the λ = 0 model, its bands squeezed around the line.
      </Callout>
      <Expand title="About this dataset">
        <DatasetCard spec={logregSyntheticSpec({ kind: "separable", n: 60, margin: 0.3, seed: 5 })} columns={["x₁", "x₂", "y"]} rows={d.X.map((x, i) => [x[0], x[1], d.y[i]])} />
      </Expand>
    </div>
  );
}

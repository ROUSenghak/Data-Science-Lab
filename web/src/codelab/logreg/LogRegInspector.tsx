"use client";

import type { ReactNode } from "react";
import { Tex, TexBlock } from "@/components/math/Tex";
import { fmt, texNum } from "@/lib/format";
import { gradient, loss, predictProba, type ClassData } from "@/lib/ml/logreg";
import { confusion } from "@/lib/ml/metrics";
import { ArrayCheck, Check, Explain } from "../Inspector";
import type { LFrame } from "./trace";

type Framework = "numpy" | "pytorch" | "sklearn";

const vec = (v: readonly number[] | null | undefined, d = 3) => (v ? `(${v.map((x) => texNum(x, d)).join(",\\ ")})` : "\\text{—}");

/** Exact agreement of integer counts. */
function CountCheck({ label, traced, recomputed }: { label: ReactNode; traced: (number | null | undefined)[]; recomputed: number[] }) {
  const ok = traced.every((v, k) => v === recomputed[k]);
  return (
    <div className="flex items-start gap-1.5 text-[12px] text-fg-2">
      <span className={ok ? "text-ok" : "text-bad"} aria-hidden>
        {ok ? "✓" : "✗"}
      </span>
      <span>
        {label}: {ok ? "identical to the browser recount" : <b className="text-bad">differ from the browser recount ({recomputed.join(", ")})</b>}
      </span>
    </div>
  );
}

export function LogRegInspector({ frame, framework, point }: { frame: LFrame; framework: Framework; point: number }) {
  const { state: s, prev, snap } = frame;
  const tol = framework === "pytorch" ? 1e-4 : 1e-9; // float32 vs float64
  const X = s.X_train ?? null;
  const y = s.y_train ?? null;
  const data: ClassData | null = X && y ? { X, y } : null;
  const n = y?.length ?? 0;
  const i = Math.min(point, Math.max(0, n - 1));
  const l2 = s.l2 ?? 0;
  const lr = s.lr ?? 0;
  const torch = framework === "pytorch";
  const sub = `_{${i + 1}}`;
  const datasetName = s.dataset === 1 ? "Breast Cancer Wisconsin (y = 1: malignant)" : "two Gaussian classes (synthetic)";

  switch (snap.step) {
    case "data":
    case "split": {
      const te = s.y_test ?? [];
      const tr = y ?? [];
      const pos = (a: number[]) => a.filter((v) => v === 1).length;
      const fracAll = (pos(tr) + pos(te)) / Math.max(1, tr.length + te.length);
      return (
        <>
          <TexBlock>{`n_{\\text{train}} = ${tr.length},\\quad n_{\\text{test}} = ${te.length},\\qquad \\text{positives: } ${pos(tr)} \\text{ and } ${pos(te)}`}</TexBlock>
          <Explain>
            Data: {datasetName}. <code>train_test_split(…, stratify=y)</code> keeps the positive fraction ({fmt(100 * fracAll, 1)}% overall) in both parts. The test rows are not used again until the evaluation step.
          </Explain>
          {te.length > 0 && (
            <div className="flex items-start gap-1.5 text-[12px] text-fg-2">
              <span className={Math.abs(pos(te) - fracAll * te.length) <= 1 ? "text-ok" : "text-bad"}>{Math.abs(pos(te) - fracAll * te.length) <= 1 ? "✓" : "✗"}</span>
              <span>
                stratified: the test set has {pos(te)} positives, {fmt(fracAll * te.length, 2)} expected (within one row)
              </span>
            </div>
          )}
        </>
      );
    }

    case "scale":
    case "tensors": {
      const cols = X?.[0]?.length ?? 0;
      const means = Array.from({ length: cols }, (_, j) => (X ? X.reduce((a, r) => a + r[j], 0) / X.length : 0));
      return (
        <>
          {s.mu && <TexBlock>{`\\boldsymbol\\mu = ${vec(s.mu, 3)},\\qquad \\boldsymbol\\sigma = ${vec(s.sd, 3)}\\qquad \\text{(training rows only)}`}</TexBlock>}
          <TexBlock>{"x_{ij} \\leftarrow (x_{ij} - \\mu_j)/\\sigma_j \\quad\\text{for training and test rows}"}</TexBlock>
          <Explain>
            {framework === "sklearn" ? (
              <>
                <code>StandardScaler.fit_transform</code> learns the statistics from the training rows; <code>transform</code> applies the same numbers to the test rows.
              </>
            ) : torch ? (
              <>The standardized rows are copied to float32 tensors; the labels become a column (n, 1), the shape of the logits.</>
            ) : (
              <>Using all rows here would leak information about the test set into training.</>
            )}
          </Explain>
          {X && <ArrayCheck label="column means of the standardized training rows" traced={means} recomputed={means.map(() => 0)} tol={1e-6} refLabel="value 0" />}
          {!X && <Explain>The standardized training matrix has more than 2000 values and is not traced.</Explain>}
        </>
      );
    }

    case "init":
      return (
        <>
          <TexBlock>{`\\mathbf w_0 = ${vec(s.w, 1)},\\quad b_0 = ${texNum(s.b, 1)}\\quad\\Rightarrow\\quad p_i = \\sigma(0) = \\tfrac12,\\quad L(\\boldsymbol\\theta_0) = \\log 2 = ${texNum(Math.LN2)}`}</TexBlock>
          <Explain>Starting at zero is safe for a convex loss (unlike neural networks, where equal weights would make hidden units identical).</Explain>
        </>
      );

    case "zero_grad":
      return <Explain>.grad of both parameters is reset to zero (or None). Without this, backward() would add this epoch&apos;s gradient to the previous one.</Explain>;

    case "forward": {
      if (!data || !s.w || s.b == null) return null;
      const z = s.w.reduce((a, wj, j) => a + wj * X![i][j], s.b);
      return (
        <>
          <TexBlock>{`z${sub} = \\mathbf w^\\top \\mathbf x${sub} + b = ${s.w.map((wj, j) => `${texNum(wj, 3, true)}\\cdot${texNum(X![i][j], 3, true)}`).join(" + ")} + ${texNum(s.b, 3, true)} = ${texNum(z, 4)}`}</TexBlock>
          <TexBlock>{`p${sub} = \\sigma(z${sub}) = ${texNum(s.p?.[i], 4)},\\qquad y${sub} = ${y![i]}`}</TexBlock>
          <Explain>
            Shown for training row {i + 1} of {n} (click a point in the plot to choose another). {torch ? <>model(X) returns the logits; σ is applied here only for inspection.</> : <>All {n} logits are one matrix–vector product.</>}
          </Explain>
          <ArrayCheck label="p" traced={s.p} recomputed={predictProba(X!, { w: s.w, b: s.b })} tol={tol} />
        </>
      );
    }

    case "loss": {
      if (!data || !s.w || s.b == null) return null;
      const L = loss(data, { w: s.w, b: s.b }, l2);
      return (
        <>
          <TexBlock>{`L = \\frac1{${n}}\\sum_i \\big[\\log(1 + e^{z_i}) - y_i z_i\\big]${l2 ? ` + \\tfrac{${texNum(l2, 3)}}{2}\\lVert\\mathbf w\\rVert^2` : ""} = ${texNum(s.loss, 6)}`}</TexBlock>
          <Explain>{torch ? <>BCEWithLogitsLoss computes the mean cross-entropy from the logits; the script adds the penalty term to report the objective that SGD with weight decay minimizes.</> : <>np.logaddexp(0, z) is log(1 + e^z) without overflow.</>}</Explain>
          <Check label="L" traced={s.loss} recomputed={L} tol={tol} />
        </>
      );
    }

    case "gradient":
    case "backward": {
      if (!data || !s.w || s.b == null || !s.dw) return null;
      const g = gradient(data, { w: s.w, b: s.b }, torch ? 0 : l2);
      return (
        <>
          <TexBlock>{`\\nabla_{\\mathbf w} L = \\tfrac1{${n}} X^\\top(\\mathbf p - \\mathbf y)${!torch && l2 ? " + \\lambda\\mathbf w" : ""} = ${vec(s.dw, 5)},\\qquad \\frac{\\partial L}{\\partial b} = ${texNum(s.db, 5)}`}</TexBlock>
          <Explain>
            {torch ? (
              <>
                Autograd differentiated the recorded graph. <code>.grad</code> holds only the cross-entropy part{l2 ? <>; weight decay adds <Tex>{"\\lambda\\mathbf w"}</Tex> in the next step</> : null}.
              </>
            ) : (
              <>
                The residual <Tex>{"\\mathbf p - \\mathbf y"}</Tex> weights each row: a confidently wrong row pushes hardest.
              </>
            )}
          </Explain>
          <ArrayCheck label="∇w L" traced={s.dw} recomputed={g.dw} tol={tol} refLabel="formula Xᵀ(p − y)/n, recomputed in the browser" />
          <Check label="∂L/∂b" traced={s.db} recomputed={g.db} tol={tol} />
        </>
      );
    }

    case "update": {
      if (!prev.w || prev.b == null || !s.w || !s.dw || s.db == null) return null;
      const step = s.dw.map((g, j) => g + (torch ? l2 * prev.w![j] : 0));
      return (
        <>
          <TexBlock>{`\\mathbf w \\leftarrow ${vec(prev.w, 4)} - ${texNum(lr, 3)}\\cdot${vec(step, 4)} = ${vec(s.w, 4)}`}</TexBlock>
          <TexBlock>{`b \\leftarrow ${texNum(prev.b, 4)} - ${texNum(lr, 3)}\\cdot${texNum(s.db, 4, true)} = ${texNum(s.b, 4)}`}</TexBlock>
          {torch && l2 > 0 && <Explain>optimizer.step() adds the weight decay λw to .grad for the weights only (the bias group has weight_decay = 0).</Explain>}
          <ArrayCheck label="w" traced={s.w} recomputed={prev.w.map((wj, j) => wj - lr * step[j])} tol={tol} />
          <Check label="b" traced={s.b} recomputed={prev.b - lr * s.db} tol={tol} />
        </>
      );
    }

    case "evaluate": {
      if (!data || !s.w || s.b == null) return null;
      return (
        <>
          <TexBlock>{`L(\\boldsymbol\\theta_T) = ${texNum(s.loss, 6)},\\qquad \\mathbf w_T = ${vec(s.w, 4)},\\ b_T = ${texNum(s.b, 4)}`}</TexBlock>
          <Explain>Inside the loop the loss is computed before each update; this is the loss of the parameters actually returned.</Explain>
          <Check label="L(θ_T)" traced={s.loss} recomputed={loss(data, { w: s.w, b: s.b }, l2)} tol={tol} />
        </>
      );
    }

    case "model":
      return (
        <>
          <TexBlock>{`\\min_{\\mathbf w, b}\\ C\\sum_i \\ell(z_i, y_i) + \\tfrac12\\lVert\\mathbf w\\rVert^2 \\iff \\min\\ \\tfrac1n\\sum_i\\ell + \\tfrac{\\lambda}{2}\\lVert\\mathbf w\\rVert^2,\\quad \\lambda = \\tfrac1{Cn} = ${texNum(1 / ((s.C ?? 1) * n), 5)}`}</TexBlock>
          <Explain>Configuring the estimator computes nothing. C is the inverse penalty strength; the intercept is not penalized.</Explain>
        </>
      );

    case "fit":
      return (
        <>
          <TexBlock>{`\\texttt{coef\\_} = ${vec(s.w, 4)},\\qquad \\texttt{intercept\\_} = ${texNum(s.b, 4)},\\qquad \\texttt{n\\_iter\\_} = ${s.n_iter ?? "—"}`}</TexBlock>
          <Explain>One untraced call to L-BFGS, a quasi-Newton method: it ran {s.n_iter} iterations and stopped when the gradient fell below tol = 1e-4. Its internal steps are not observable here.</Explain>
        </>
      );

    case "test": {
      const p = s.p_test;
      const yt = s.y_test;
      if (!p || !yt || s.threshold == null) return null;
      const c = confusion(yt, p, s.threshold);
      const Xt = s.X_test;
      return (
        <>
          <TexBlock>{`\\hat y = [\\,p \\ge ${texNum(s.threshold, 2)}\\,]:\\qquad \\begin{bmatrix}\\mathrm{TN} & \\mathrm{FP}\\\\ \\mathrm{FN} & \\mathrm{TP}\\end{bmatrix} = \\begin{bmatrix}${s.tn} & ${s.fp}\\\\ ${s.fn} & ${s.tp}\\end{bmatrix},\\qquad \\text{accuracy} = ${texNum(s.accuracy, 4)}${s.auc != null ? `,\\quad \\text{AUC} = ${texNum(s.auc, 4)}` : ""}`}</TexBlock>
          <Explain>
            {yt.length} held-out rows, standardized with the training statistics. Recall here is {s.tp != null && s.fn != null && s.tp + s.fn > 0 ? fmt(s.tp / (s.tp + s.fn), 3) : "—"}; change <code>threshold</code> and run again to trade it against precision.
          </Explain>
          <CountCheck label="TP, FP, FN, TN" traced={[s.tp, s.fp, s.fn, s.tn]} recomputed={[c.tp, c.fp, c.fn, c.tn]} />
          {Xt && s.w && s.b != null && <ArrayCheck label="p_test" traced={p} recomputed={predictProba(Xt, { w: s.w, b: s.b })} tol={tol} refLabel="σ(X_test w + b), recomputed" />}
        </>
      );
    }

    case "check": {
      const gmax = Math.max(...(s.grad_w ?? []).map(Math.abs), Math.abs(s.grad_b ?? 0));
      const recomputed = data && s.w && s.b != null ? gradient(data, { w: s.w, b: s.b }, 1 / ((s.C ?? 1) * n)) : null;
      return (
        <>
          <TexBlock>{`\\max\\big|\\nabla\\big(\\tfrac1n\\textstyle\\sum\\ell + \\tfrac{1}{2Cn}\\lVert\\mathbf w\\rVert^2\\big)\\big| = ${texNum(gmax, 3)}`}</TexBlock>
          <Explain>Our own NumPy gradient of the penalized loss at scikit-learn&apos;s solution. At the exact minimum it is zero; L-BFGS stops at tol = 1e-4, so a small nonzero value is expected.</Explain>
          <div className="flex items-start gap-1.5 text-[12px] text-fg-2">
            <span className={gmax <= 1e-4 ? "text-ok" : "text-warn"}>{gmax <= 1e-4 ? "✓" : "!"}</span>
            <span>
              {gmax <= 1e-4 ? "within" : "above"} the solver&apos;s tolerance 1e-4
            </span>
          </div>
          {recomputed && <ArrayCheck label="NumPy gradient" traced={s.grad_w} recomputed={recomputed.dw} tol={1e-9} refLabel="TypeScript gradient at coef_" />}
          {!data && <Explain>With all 30 features the training matrix is not traced, so the browser cannot recompute the gradient; the NumPy value above is from the Python run.</Explain>}
        </>
      );
    }
  }
  return null;
}

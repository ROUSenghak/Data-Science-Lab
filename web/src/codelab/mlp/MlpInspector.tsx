"use client";

import { TexBlock } from "@/components/math/Tex";
import { texNum } from "@/lib/format";
import { accuracy, backward, forward, lossFromLogits, type Activation, type MLP } from "@/lib/ml/mlp";
import type { TraceFrame } from "../fold";
import { ArrayCheck, Check, Explain } from "../Inspector";
import type { MlpState } from "../types";

export type MFrame = TraceFrame<MlpState>;

export const modelOf = (s: MlpState): MLP | null => (s.W1 && s.b1 && s.W2 && s.b2 != null ? { W1: s.W1, b1: s.b1, W2: s.W2, b2: s.b2 } : null);
const vec = (v: readonly number[] | null | undefined, d = 3) => (v ? `(${v.map((x) => texNum(x, d)).join(",\\ ")})` : "\\text{—}");
const mat = (m: number[][] | null | undefined, d = 3) => (m ? `\\begin{bmatrix}${m.map((r) => r.map((x) => texNum(x, d)).join(" & ")).join("\\\\")}\\end{bmatrix}` : "\\text{—}");

/**
 * Parameters of the forward pass that produced the current snapshot: in the NumPy loop the
 * update step changes W1 … b2 one line at a time, so the forward/backward steps use the state
 * at the latest "hidden" (or "forward") snapshot.
 */
export function forwardParams(frames: MFrame[], i: number): MLP | null {
  for (let k = i; k >= 0; k--) {
    const st = frames[k].snap.step;
    if (st === "hidden" || st === "forward" || st === "init" || st === "evaluate") return modelOf(frames[k].state);
  }
  return null;
}

export function MlpInspector({ frames, i, framework, point }: { frames: MFrame[]; i: number; framework: "numpy" | "pytorch"; point: number }) {
  const frame = frames[i];
  const { state: s, prev, snap } = frame;
  const act: Activation = s.activation === 1 ? "relu" : "tanh";
  const tol = framework === "pytorch" ? 2e-5 : 1e-9;
  const X = s.X;
  const y = s.y;
  const m = forwardParams(frames, i);
  if (!X || !y) return null;
  const n = X.length;
  const r = Math.min(point, n - 1);
  const f = m ? forward(X, m, act) : null;
  const g = m && f ? backward(X, y, m, act, f) : null;

  switch (snap.step) {
    case "data":
      return (
        <>
          <TexBlock>{`X \\in \\mathbb R^{${n}\\times 2},\\quad \\mathbf y \\in \\{0,1\\}^{${n}},\\quad \\text{class 1: } ${y.filter((v) => v === 1).length}`}</TexBlock>
          <Explain>Two classes that no straight line separates. The same seed gives the same points in both implementations.</Explain>
        </>
      );
    case "init":
      return (
        <>
          <TexBlock>{`W_1 = ${mat(s.W1)},\\quad \\mathbf b_1 = ${vec(s.b1, 1)},\\quad \\mathbf w_2 = ${vec(s.W2)},\\quad b_2 = ${texNum(s.b2, 1)}`}</TexBlock>
          <Explain>Random weights break the symmetry between hidden units; with init_scale = 0 every unit stays identical and nothing trains.</Explain>
        </>
      );
    case "zero_grad":
      return <Explain>All four .grad tensors are cleared; backward() would otherwise add to the previous epoch&apos;s gradients.</Explain>;
    case "hidden":
      if (!f) return null;
      return (
        <>
          <TexBlock>{`Z_{1,${r + 1}} = \\mathbf x_{${r + 1}}^\\top W_1 + \\mathbf b_1 = ${vec(f.Z1[r])},\\qquad A_{1,${r + 1}} = ${act === "tanh" ? "\\tanh" : "\\operatorname{ReLU}"}(Z_{1,${r + 1}}) = ${vec(f.A1[r])}`}</TexBlock>
          <Explain>Row {r + 1} of the {n}×{s.b1?.length} hidden layer, recomputed in your browser from the traced parameters; the tracer recorded per-unit means of A₁ to check it.</Explain>
          <ArrayCheck label="mean activation per unit" traced={s.unit_mean} recomputed={f.A1[0].map((_, j) => f.A1.reduce((a, row) => a + row[j], 0) / n)} tol={1e-9} refLabel="mean of the browser's A₁" />
          {act === "relu" && <ArrayCheck label="fraction of points where each unit is active" traced={s.unit_active} recomputed={f.Z1[0].map((_, j) => f.Z1.filter((row) => row[j] > 0).length / n)} tol={0} refLabel="browser count" />}
        </>
      );
    case "output":
    case "forward":
      if (!f) return null;
      return (
        <>
          <TexBlock>{`z_{${r + 1}} = A_{1,${r + 1}}\\mathbf w_2 + b_2 = ${texNum(f.z[r], 4)},\\qquad p_{${r + 1}} = \\sigma(z_{${r + 1}}) = ${texNum(s.p?.[r], 4)},\\quad y_{${r + 1}} = ${y[r]}`}</TexBlock>
          <Explain>{framework === "pytorch" ? "model(X) ran both layers; σ is applied for inspection only (the loss takes logits)." : "The output layer is logistic regression on the hidden features."}</Explain>
          <ArrayCheck label="p" traced={s.p} recomputed={f.p} tol={tol} refLabel="browser forward pass" />
        </>
      );
    case "loss":
      if (!f) return null;
      return (
        <>
          <TexBlock>{`L = \\tfrac1{${n}}\\textstyle\\sum_i \\log(1+e^{z_i}) - y_iz_i = ${texNum(s.loss, 6)}`}</TexBlock>
          <Check label="L" traced={s.loss} recomputed={lossFromLogits(f.z, y)} tol={tol} />
        </>
      );
    case "backward_output":
      if (!g) return null;
      return (
        <>
          <TexBlock>{`\\boldsymbol\\delta = (\\mathbf p - \\mathbf y)/${n},\\qquad \\nabla\\mathbf w_2 = A_1^\\top\\boldsymbol\\delta = ${vec(s.dW2, 4)},\\qquad \\nabla b_2 = \\textstyle\\sum_i\\delta_i = ${texNum(s.db2, 4)}`}</TexBlock>
          <Explain>Exactly the logistic-regression gradient, with the hidden features A₁ in place of X.</Explain>
          <ArrayCheck label="∇w₂" traced={s.dW2} recomputed={g.W2} tol={tol} />
          <Check label="∇b₂" traced={s.db2} recomputed={g.b2} tol={tol} />
        </>
      );
    case "backward_hidden":
    case "backward":
      if (!g) return null;
      return (
        <>
          <TexBlock>{`\\Delta = (\\boldsymbol\\delta\\,\\mathbf w_2^\\top)\\odot\\varphi'(Z_1),\\qquad \\nabla W_1 = X^\\top\\Delta = ${mat(s.dW1, 4)},\\qquad \\nabla\\mathbf b_1 = ${vec(s.db1, 4)}`}</TexBlock>
          {framework === "pytorch" && <TexBlock>{`\\nabla\\mathbf w_2 = ${vec(s.dW2, 4)},\\qquad \\nabla b_2 = ${texNum(s.db2, 4)}`}</TexBlock>}
          <Explain>{framework === "pytorch" ? "Autograd walked the recorded graph backwards. The checks compare its .grad with the hand-derived formulas, evaluated in your browser." : "The output error δ goes back through w₂ and is gated by φ′(Z₁): saturated or inactive units pass back little or nothing."}</Explain>
          <ArrayCheck label="∇W₁" traced={s.dW1?.flat()} recomputed={g.W1.flat()} tol={tol} refLabel="formula XᵀΔ, in the browser" />
          <ArrayCheck label="∇b₁" traced={s.db1} recomputed={g.b1} tol={tol} />
          {framework === "pytorch" && <ArrayCheck label="∇w₂" traced={s.dW2} recomputed={g.W2} tol={tol} />}
        </>
      );
    case "update": {
      if (!m || !s.dW1 || !s.W1) return null;
      const eta = s.lr ?? 0;
      return (
        <>
          <TexBlock>{`W_1 \\leftarrow W_1 - ${texNum(eta, 3)}\\,\\nabla W_1 = ${mat(s.W1)}`}</TexBlock>
          <Explain>All four parameter tensors take one step against their gradients{framework === "numpy" ? " (four lines, recorded as one snapshot)" : " inside optimizer.step()"}.</Explain>
          <ArrayCheck label="W₁" traced={s.W1.flat()} recomputed={m.W1.flat().map((w, k) => w - eta * s.dW1!.flat()[k])} tol={tol} />
          {prev.W2 && s.dW2 && s.W2 !== prev.W2 && <ArrayCheck label="w₂" traced={s.W2} recomputed={m.W2.map((w, k) => w - eta * s.dW2![k])} tol={tol} />}
        </>
      );
    }
    case "evaluate":
      if (!f) return null;
      return (
        <>
          <TexBlock>{`L(\\boldsymbol\\theta_T) = ${texNum(s.loss, 6)},\\qquad \\text{training accuracy} = ${texNum(s.accuracy, 4)}`}</TexBlock>
          <Explain>A forward pass of the trained network. These data have no held-out split in the Code Lab; the playground evaluates on held-out points.</Explain>
          <Check label="L(θ_T)" traced={s.loss} recomputed={lossFromLogits(f.z, y)} tol={tol} />
          <Check label="accuracy" traced={s.accuracy} recomputed={accuracy(f.p, y)} tol={1e-12} />
        </>
      );
  }
  return null;
}

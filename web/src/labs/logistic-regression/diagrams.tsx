import { SketchArrow, SketchBox, SketchEllipse, SketchFigure, SketchLabel } from "@/components/diagram/Sketch";
import { Tex } from "@/components/math/Tex";

const Sub = ({ children }: { children: React.ReactNode }) => <span className="mt-0.5 block text-[12px] text-fg-3">{children}</span>;

/**
 * One epoch of full-batch gradient descent for logistic regression, as computed by logreg.ts and
 * logreg_numpy.py: logits z = Xw + b → p = σ(z) → cross-entropy with y → gradient Xᵀ(p − y)/n (+ λw)
 * → update. `n` and `d` write the actual sizes into the shapes.
 */
export function LogRegPipelineDiagram({ n, d }: { n?: number; d?: number }) {
  const N = n != null ? String(n) : "n";
  const D = d != null ? String(d) : "d";
  return (
    <SketchFigure
      width={780}
      height={330}
      title="One epoch of gradient descent for logistic regression"
      description={`The features X (${N} rows, ${D} columns) and the parameters w (${D} numbers) and b give the logits z = Xw + b, one per row. The sigmoid turns each logit into a probability p. Together with the labels y, the probabilities give the scalar cross-entropy loss L. The backward pass (dashed) gives the gradient: X transposed times (p − y) divided by n, plus λw, and the mean of p − y for b. The update θ ← θ − η∇L with learning rate η gives the parameters of the next epoch.`}
      legend={["data", "param", "op", "hyper", "grad"]}
    >
      <SketchBox id="lg-X" x={190} y={14} w={150} h={50} tone="data">
        <span>
          <Tex>{`X \\in \\mathbb R^{${N}\\times ${D}}`}</Tex>
          <Sub>standardized features</Sub>
        </span>
      </SketchBox>
      <SketchBox id="lg-y" x={560} y={14} w={150} h={50} tone="data">
        <span>
          <Tex>{`\\mathbf y \\in \\{0,1\\}^{${N}}`}</Tex>
          <Sub>labels</Sub>
        </span>
      </SketchBox>
      <SketchEllipse id="lg-theta" cx={80} cy={152} rx={66} ry={36} tone="param">
        <span>
          <Tex>{`\\mathbf w \\in \\mathbb R^{${D}},\\ b`}</Tex>
        </span>
      </SketchEllipse>

      <SketchBox id="lg-z" x={180} y={124} w={160} h={58} tone="op">
        <span>
          <Tex>{"\\mathbf z = X\\mathbf w + b"}</Tex>
          <Sub>logits (log-odds) · {N} values</Sub>
        </span>
      </SketchBox>
      <SketchBox id="lg-p" x={385} y={124} w={140} h={58} tone="op">
        <span>
          <Tex>{"\\mathbf p = \\sigma(\\mathbf z)"}</Tex>
          <Sub>probabilities · {N} values</Sub>
        </span>
      </SketchBox>
      <SketchBox id="lg-L" x={570} y={124} w={190} h={58} tone="op">
        <span>
          <Tex>{"L = \\tfrac1n\\textstyle\\sum_i \\ell(z_i, y_i) + \\tfrac\\lambda2\\lVert\\mathbf w\\rVert^2"}</Tex>
          <Sub>cross-entropy · one number</Sub>
        </span>
      </SketchBox>

      <SketchBox id="lg-grad" x={545} y={250} w={215} h={66} tone="grad" dashed>
        <span>
          <Tex>{"\\nabla_{\\mathbf w} L = \\tfrac1n X^\\top(\\mathbf p - \\mathbf y) + \\lambda\\mathbf w"}</Tex>
          <Tex>{"\\partial L/\\partial b = \\overline{\\mathbf p - \\mathbf y}"}</Tex>
        </span>
      </SketchBox>
      <SketchBox id="lg-update" x={180} y={254} w={170} h={56} tone="op">
        <span>
          <Tex>{"\\boldsymbol\\theta \\leftarrow \\boldsymbol\\theta - \\eta\\,\\nabla L"}</Tex>
          <Sub>update</Sub>
        </span>
      </SketchBox>
      <SketchBox id="lg-eta" x={16} y={258} w={124} h={48} tone="hyper">
        <span>
          <Tex>{"\\eta,\\ \\lambda"}</Tex> <span className="text-[12px]">step, penalty</span>
        </span>
      </SketchBox>

      <SketchArrow id="lga-x" points={[{ x: 262, y: 64 }, { x: 262, y: 123 }]} />
      <SketchArrow id="lga-y" points={[{ x: 650, y: 64 }, { x: 650, y: 123 }]} />
      <SketchArrow id="lga-th" points={[{ x: 147, y: 152 }, { x: 179, y: 152 }]} tone="param" />
      <SketchArrow id="lga-z" points={[{ x: 341, y: 153 }, { x: 384, y: 153 }]} />
      <SketchArrow id="lga-p" points={[{ x: 526, y: 153 }, { x: 569, y: 153 }]} />
      <SketchArrow id="lga-back" points={[{ x: 680, y: 183 }, { x: 676, y: 249 }]} tone="grad" dashed label="backward" labelAt={{ x: 686, y: 200 }} labelSize={[80, 26]} />
      <SketchArrow id="lga-g" points={[{ x: 544, y: 283 }, { x: 351, y: 283 }]} tone="grad" dashed label={<>∇L: {D} + 1 numbers</>} labelAt={{ x: 380, y: 254 }} labelSize={[150, 26]} />
      <SketchArrow id="lga-eta" points={[{ x: 141, y: 282 }, { x: 179, y: 282 }]} tone="hyper" />
      <SketchArrow id="lga-next" points={[{ x: 205, y: 253 }, { x: 150, y: 226 }, { x: 104, y: 189 }]} curve label="next epoch" labelAt={{ x: 150, y: 200 }} labelSize={[90, 24]} />
      <SketchLabel x={370} y={188} w={180} h={56} note>
        p − y: the same residual form as linear regression
      </SketchLabel>
    </SketchFigure>
  );
}

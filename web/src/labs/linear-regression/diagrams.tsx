import { SketchArrow, SketchBox, SketchEllipse, SketchFigure, SketchLabel } from "@/components/diagram/Sketch";
import { Tex } from "@/components/math/Tex";

const Sub = ({ children }: { children: React.ReactNode }) => <span className="mt-0.5 block text-[12px] text-fg-3">{children}</span>;

/**
 * One epoch of full-batch gradient descent for ŷ = wx + b, as computed by linreg.ts and the
 * NumPy template: forward (ŷ, r, L), backward (∇L), update (θ ← θ − η∇L).
 * `n` writes the actual sample count into the dimensions; omitted, the dimensions stay symbolic.
 */
export function LinRegPipelineDiagram({ n }: { n?: number }) {
  const N = n != null ? String(n) : "n";
  return (
    <SketchFigure
      width={760}
      height={320}
      title="One epoch of gradient descent for linear regression"
      description={`Data x and y (each with ${N} entries) and the parameters θ = (w, b) feed the prediction ŷ = wx + b. The residual r = ŷ − y gives the scalar loss L = mean of r squared. The backward pass (dashed) gives the gradient ∇L, a vector of two numbers. The update θ ← θ − η∇L, with learning rate η, produces the parameters of the next epoch.`}
      legend={["data", "param", "op", "hyper", "grad"]}
    >
      <SketchLabel x={14} y={14} w={170} h={70} note>
        one epoch: forward, loss, backward, update, on all {N} points
      </SketchLabel>

      <SketchBox id="lr-x" x={195} y={16} w={130} h={48} tone="data">
        <Tex>{`\\mathbf x \\in \\mathbb R^{${N}}`}</Tex>
      </SketchBox>
      <SketchBox id="lr-y" x={405} y={16} w={130} h={48} tone="data">
        <Tex>{`\\mathbf y \\in \\mathbb R^{${N}}`}</Tex>
      </SketchBox>
      <SketchEllipse id="lr-theta" cx={85} cy={151} rx={64} ry={32} tone="param">
        <Tex>{"\\boldsymbol\\theta = (w, b)"}</Tex>
      </SketchEllipse>

      <SketchBox id="lr-yhat" x={180} y={122} w={160} h={58} tone="op">
        <span>
          <Tex>{"\\hat{\\mathbf y} = w\\,\\mathbf x + b"}</Tex>
          <Sub>prediction · {N} values</Sub>
        </span>
      </SketchBox>
      <SketchBox id="lr-r" x={400} y={122} w={140} h={58} tone="op">
        <span>
          <Tex>{"\\mathbf r = \\hat{\\mathbf y} - \\mathbf y"}</Tex>
          <Sub>residuals · {N} values</Sub>
        </span>
      </SketchBox>
      <SketchBox id="lr-L" x={590} y={122} w={150} h={58} tone="op">
        <span>
          <Tex>{"L = \\tfrac1n \\textstyle\\sum_i r_i^2"}</Tex>
          <Sub>loss · one number</Sub>
        </span>
      </SketchBox>

      <SketchBox id="lr-grad" x={570} y={245} w={175} h={62} tone="grad" dashed>
        <span>
          <Tex>{"\\nabla L = \\tfrac2n\\begin{bmatrix}\\sum_i r_i x_i \\\\ \\sum_i r_i\\end{bmatrix}"}</Tex>
        </span>
      </SketchBox>
      <SketchBox id="lr-update" x={180} y={248} w={170} h={56} tone="op">
        <span>
          <Tex>{"\\boldsymbol\\theta \\leftarrow \\boldsymbol\\theta - \\eta\\,\\nabla L"}</Tex>
          <Sub>update</Sub>
        </span>
      </SketchBox>
      <SketchBox id="lr-eta" x={20} y={252} w={115} h={48} tone="hyper">
        <span>
          <Tex>\eta</Tex> <span className="text-[12.5px]">learning rate</span>
        </span>
      </SketchBox>

      <SketchArrow id="a-x" points={[{ x: 260, y: 64 }, { x: 260, y: 121 }]} />
      <SketchArrow id="a-y" points={[{ x: 470, y: 64 }, { x: 470, y: 121 }]} />
      <SketchArrow id="a-th" points={[{ x: 150, y: 151 }, { x: 179, y: 151 }]} tone="param" />
      <SketchArrow id="a-yh" points={[{ x: 341, y: 151 }, { x: 399, y: 151 }]} />
      <SketchArrow id="a-r" points={[{ x: 541, y: 151 }, { x: 589, y: 151 }]} />
      <SketchArrow id="a-back" points={[{ x: 664, y: 181 }, { x: 660, y: 244 }]} tone="grad" dashed label="backward" labelAt={{ x: 668, y: 196 }} labelSize={[80, 26]} />
      <SketchArrow id="a-g" points={[{ x: 569, y: 277 }, { x: 351, y: 277 }]} tone="grad" dashed label={<>∇L: two numbers</>} labelAt={{ x: 395, y: 248 }} labelSize={[140, 26]} />
      <SketchArrow id="a-eta" points={[{ x: 136, y: 276 }, { x: 179, y: 276 }]} tone="hyper" />
      <SketchArrow id="a-next" points={[{ x: 205, y: 247 }, { x: 150, y: 222 }, { x: 108, y: 185 }]} curve label="next epoch" labelAt={{ x: 150, y: 196 }} labelSize={[90, 24]} />
    </SketchFigure>
  );
}

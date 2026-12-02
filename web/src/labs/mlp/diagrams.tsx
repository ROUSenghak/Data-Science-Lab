import { SketchArrow, SketchBox, SketchEllipse, SketchFigure, SketchLabel } from "@/components/diagram/Sketch";
import { Tex } from "@/components/math/Tex";

const Sub = ({ children }: { children: React.ReactNode }) => <span className="mt-0.5 block text-[12px] text-fg-3">{children}</span>;

/**
 * One epoch of the one-hidden-layer network as computed by mlp.ts and mlp_numpy.py, with shapes:
 * forward X → Z₁ → A₁ → z → p → L, backward (dashed) δ → (∇w₂, ∇b₂) and Δ → (∇W₁, ∇b₁).
 */
export function MlpLayerDiagram({ n, d, H }: { n?: number; d?: number; H?: number }) {
  const N = n != null ? String(n) : "n";
  const D = d != null ? String(d) : "d";
  const Hs = H != null ? String(H) : "H";
  return (
    <SketchFigure
      width={800}
      height={360}
      title="Forward and backward pass of a one-hidden-layer network"
      description={`X (${N} rows, ${D} features) is multiplied by W1 (${D} by ${Hs}) and shifted by b1, giving pre-activations Z1 (${N} by ${Hs}); the activation φ gives the hidden features A1. The output layer computes logits z = A1 w2 + b2 (${N} values), probabilities p = σ(z) and the cross-entropy L. Backward (dashed): δ = (p − y)/n gives the output-layer gradients; δ is sent back through w2 and multiplied by φ'(Z1) to give Δ, which gives the gradients of W1 and b1. The same W1 is used for every row.`}
      legend={["data", "param", "op", "grad"]}
    >
      <SketchBox id="m-X" x={14} y={60} w={110} h={56} tone="data">
        <span>
          <Tex>{`X \\in \\mathbb R^{${N}\\times ${D}}`}</Tex>
        </span>
      </SketchBox>
      <SketchEllipse id="m-W1" cx={226} cy={34} rx={78} ry={26} tone="param">
        <Tex>{`W_1 \\in \\mathbb R^{${D}\\times ${Hs}},\\ \\mathbf b_1`}</Tex>
      </SketchEllipse>
      <SketchBox id="m-Z1" x={160} y={86} w={136} h={56} tone="op">
        <span>
          <Tex>{"Z_1 = XW_1 + \\mathbf b_1"}</Tex>
          <Sub>
            <Tex>{`${N}\\times ${Hs}`}</Tex> pre-activations
          </Sub>
        </span>
      </SketchBox>
      <SketchBox id="m-A1" x={330} y={86} w={128} h={56} tone="op">
        <span>
          <Tex>{"A_1 = \\varphi(Z_1)"}</Tex>
          <Sub>hidden features</Sub>
        </span>
      </SketchBox>
      <SketchEllipse id="m-W2" cx={548} cy={34} rx={70} ry={26} tone="param">
        <Tex>{`\\mathbf w_2 \\in \\mathbb R^{${Hs}},\\ b_2`}</Tex>
      </SketchEllipse>
      <SketchBox id="m-z" x={492} y={86} w={128} h={56} tone="op">
        <span>
          <Tex>{"\\mathbf z = A_1\\mathbf w_2 + b_2"}</Tex>
          <Sub>{N} logits</Sub>
        </span>
      </SketchBox>
      <SketchBox id="m-L" x={652} y={86} w={136} h={56} tone="op">
        <span>
          <Tex>{"L(\\sigma(\\mathbf z), \\mathbf y)"}</Tex>
          <Sub>cross-entropy</Sub>
        </span>
      </SketchBox>

      <SketchBox id="m-d" x={640} y={236} w={150} h={58} tone="grad" dashed>
        <span>
          <Tex>{"\\boldsymbol\\delta = (\\mathbf p - \\mathbf y)/n"}</Tex>
          <Sub>∂L/∂z, as in logistic regression</Sub>
        </span>
      </SketchBox>
      <SketchBox id="m-g2" x={470} y={290} w={150} h={56} tone="grad" dashed>
        <span>
          <Tex>{"\\nabla\\mathbf w_2 = A_1^\\top\\boldsymbol\\delta"}</Tex>
        </span>
      </SketchBox>
      <SketchBox id="m-D" x={300} y={226} w={200} h={58} tone="grad" dashed>
        <span>
          <Tex>{"\\Delta = (\\boldsymbol\\delta\\,\\mathbf w_2^\\top)\\odot\\varphi'(Z_1)"}</Tex>
          <Sub>∂L/∂Z₁: the signal sent back</Sub>
        </span>
      </SketchBox>
      <SketchBox id="m-g1" x={110} y={288} w={170} h={58} tone="grad" dashed>
        <span>
          <Tex>{"\\nabla W_1 = X^\\top\\Delta,\\ \\nabla\\mathbf b_1 = \\textstyle\\sum_i\\Delta_i"}</Tex>
        </span>
      </SketchBox>

      <SketchArrow id="ma-1" points={[{ x: 125, y: 98 }, { x: 159, y: 110 }]} />
      <SketchArrow id="ma-2" points={[{ x: 226, y: 61 }, { x: 228, y: 85 }]} tone="param" />
      <SketchArrow id="ma-3" points={[{ x: 297, y: 114 }, { x: 329, y: 114 }]} />
      <SketchArrow id="ma-4" points={[{ x: 459, y: 114 }, { x: 491, y: 114 }]} />
      <SketchArrow id="ma-5" points={[{ x: 548, y: 61 }, { x: 552, y: 85 }]} tone="param" />
      <SketchArrow id="ma-6" points={[{ x: 621, y: 114 }, { x: 651, y: 114 }]} />
      <SketchArrow id="mb-1" points={[{ x: 718, y: 143 }, { x: 716, y: 235 }]} tone="grad" dashed label="backward" labelAt={{ x: 724, y: 170 }} labelSize={[76, 24]} />
      <SketchArrow id="mb-2" points={[{ x: 660, y: 295 }, { x: 621, y: 312 }]} tone="grad" dashed />
      <SketchArrow id="mb-3" points={[{ x: 639, y: 262 }, { x: 501, y: 258 }]} tone="grad" dashed label="through w₂" labelAt={{ x: 528, y: 228 }} labelSize={[90, 24]} />
      <SketchArrow id="mb-4" points={[{ x: 330, y: 285 }, { x: 281, y: 308 }]} tone="grad" dashed />
      <SketchLabel x={20} y={170} w={250} h={60} note>
        the same W₁ for all {N} rows: its gradient sums their contributions (Xᵀ…)
      </SketchLabel>
    </SketchFigure>
  );
}

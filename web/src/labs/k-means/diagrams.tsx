import { SketchArrow, SketchBox, SketchDiamond, SketchFigure, SketchLabel } from "@/components/diagram/Sketch";
import { Tex } from "@/components/math/Tex";

const Sub = ({ children }: { children: React.ReactNode }) => <span className="mt-0.5 block text-[12px] text-fg-3">{children}</span>;

/**
 * Lloyd's algorithm as implemented in kmeans.ts and kmeans_numpy.py: initialize, then repeat
 * distances → assignment → update until no label changes. Shapes are written with the actual
 * n, d, K when given.
 */
export function LloydCycleDiagram({ n, d, k }: { n?: number; d?: number; k?: number }) {
  const N = n != null ? String(n) : "n";
  const D = d != null ? String(d) : "d";
  const K = k != null ? String(k) : "K";
  return (
    <SketchFigure
      width={760}
      height={300}
      title="Lloyd's algorithm for K-Means"
      description={`The data X (${N} points with ${D} features) and the choice of K and initialization give initial centroids μ⁽⁰⁾. Each iteration computes the ${N} by ${K} matrix of squared distances, assigns every point to its nearest centroid, and moves every centroid to the mean of its points. If no label changed, the algorithm stops and returns labels, centroids and J; otherwise it repeats. J never increases.`}
      legend={["data", "param", "op", "hyper"]}
    >
      <SketchBox id="km-X" x={20} y={24} w={150} h={56} tone="data">
        <span>
          <Tex>{`X \\in \\mathbb R^{${N}\\times ${D}}`}</Tex>
          <Sub>one row per point</Sub>
        </span>
      </SketchBox>
      <SketchBox id="km-hyp" x={20} y={132} w={150} h={56} tone="hyper">
        <span>
          <Tex>K</Tex>, init method, seed
        </span>
      </SketchBox>
      <SketchBox id="km-init" x={205} y={78} w={140} h={58} tone="param">
        <span>
          <Tex>{`\\mu^{(0)} \\in \\mathbb R^{${K}\\times ${D}}`}</Tex>
          <Sub>initialize</Sub>
        </span>
      </SketchBox>

      <SketchBox id="km-dist" x={380} y={24} w={170} h={58} tone="op">
        <span>
          <Tex>{"D_{ij} = \\lVert x_i - \\mu_j \\rVert^2"}</Tex>
          <Sub>
            distances · <Tex>{`${N}\\times ${K}`}</Tex>
          </Sub>
        </span>
      </SketchBox>
      <SketchBox id="km-assign" x={590} y={24} w={150} h={58} tone="op">
        <span>
          <Tex>{"c_i = \\arg\\min_j D_{ij}"}</Tex>
          <Sub>assign · ties → lowest j</Sub>
        </span>
      </SketchBox>
      <SketchBox id="km-update" x={590} y={204} w={150} h={58} tone="param">
        <span>
          <Tex>{"\\mu_j = \\tfrac{1}{|C_j|}\\textstyle\\sum_{i\\in C_j} x_i"}</Tex>
          <Sub>update · empty: keep μⱼ</Sub>
        </span>
      </SketchBox>
      <SketchDiamond id="km-check" cx={465} cy={233} w={170} h={72} tone="op">
        <span className="text-[13px]">any label changed?</span>
      </SketchDiamond>
      <SketchBox id="km-out" x={205} y={205} w={140} h={56} tone="op">
        <span>
          return <Tex>{"c,\\ \\mu,\\ J"}</Tex>
        </span>
      </SketchBox>

      <SketchArrow id="k-a1" points={[{ x: 171, y: 55 }, { x: 204, y: 92 }]} />
      <SketchArrow id="k-a2" points={[{ x: 171, y: 158 }, { x: 204, y: 122 }]} tone="hyper" />
      <SketchArrow id="k-a3" points={[{ x: 346, y: 96 }, { x: 379, y: 64 }]} tone="param" />
      <SketchArrow id="k-a4" points={[{ x: 551, y: 53 }, { x: 589, y: 53 }]} />
      <SketchArrow id="k-a5" points={[{ x: 665, y: 83 }, { x: 665, y: 203 }]} />
      <SketchArrow id="k-a6" points={[{ x: 589, y: 233 }, { x: 551, y: 233 }]} />
      <SketchArrow id="k-a7" points={[{ x: 465, y: 196 }, { x: 465, y: 83 }]} label="yes: repeat" labelAt={{ x: 378, y: 128 }} labelSize={[84, 24]} />
      <SketchArrow id="k-a8" points={[{ x: 379, y: 233 }, { x: 346, y: 233 }]} label="no" labelAt={{ x: 348, y: 203 }} labelSize={[30, 24]} />

      <SketchLabel x={478} y={96} w={180} h={34}>
        <span className="text-[12.5px]">
          <Tex>{"J(c^{(t)},\\mu^{(t-1)}) \\ge J(c^{(t)},\\mu^{(t)})"}</Tex>
        </span>
      </SketchLabel>
      <SketchLabel x={488} y={134} w={160} h={30} note>
        J never increases
      </SketchLabel>
    </SketchFigure>
  );
}

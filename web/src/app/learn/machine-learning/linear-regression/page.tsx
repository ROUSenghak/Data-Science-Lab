import type { Metadata } from "next";
import Link from "next/link";
import { DatasetCard } from "@/components/data/DatasetCard";
import { Tex, TexBlock } from "@/components/math/Tex";
import { Exercise, Figure, Lead, LessonLayout, SpecTable, TryIt } from "@/components/ui/lesson";
import { Callout, Expand, SectionHeading } from "@/components/ui/primitives";
import { diabetesBMI } from "@/lib/data/real";
import { linregSyntheticSpec } from "@/lib/data/synthetic";
import { fmt, texNum } from "@/lib/format";
import { centerX, generateDataset, stability } from "@/lib/ml/linreg";
import { LinRegPipelineDiagram } from "@/labs/linear-regression/diagrams";
import { EXAMPLE_LR, exampleStep, LESSON_DATA } from "@/labs/linear-regression/example";
import { LessonFit, LessonGD } from "@/labs/linear-regression/LessonWidgets";

export const metadata: Metadata = {
  title: "Linear Regression",
  description: "Least squares in closed form and by gradient descent, the stability limit of the learning rate, and failure cases.",
};

const link = "text-accent underline underline-offset-2";
const code = "font-mono text-[13px]";

export default function LinearRegressionLesson() {
  const data = generateDataset(LESSON_DATA);
  const ex = exampleStep();
  const real = diabetesBMI();
  const rawStab = stability(real.data);
  const cenStab = stability(centerX(real.data));
  const v = (x: number, d = 4) => texNum(x, d);

  return (
    <LessonLayout topic="linear-regression" prerequisites="derivatives, sums, basic matrix notation · about 35 minutes" next={<><Link href="/learn" className="text-fg-2 hover:text-fg">← All topics</Link><Link href="/learn/machine-learning/logistic-regression" className="text-fg-2 hover:text-fg">Logistic regression →</Link></>}>
      {/* 1 */}
      <SectionHeading id="problem">Problem and data</SectionHeading>
      <Lead>
        Predict a number <Tex>y</Tex> from a feature <Tex>x</Tex> with a straight line. This is <b className="font-medium text-fg">supervised regression</b>: each training sample is a pair <Tex>{"(x_i, y_i)"}</Tex> whose target is known. It is the smallest model trained by minimizing a loss, and its loss, gradient and learning rate reappear unchanged in neural networks.
      </Lead>
      <div className="prose-lab">
        <p>
          The data are <Tex>n</Tex> pairs, stored as two vectors <Tex>{"\\mathbf x, \\mathbf y \\in \\mathbb R^n"}</Tex>. One sample is one entry of each. Here there is one feature; with <Tex>d</Tex> features, <Tex>{"x_i"}</Tex> becomes a row of a matrix <Tex>{"X \\in \\mathbb R^{n \\times d}"}</Tex> and every formula below keeps its form. The lesson&apos;s figures use this dataset:
        </p>
      </div>
      <div className="my-4">
        <DatasetCard spec={linregSyntheticSpec(LESSON_DATA)} columns={["x", "y"]} rows={data.x.map((x, i) => [x, data.y[i]])} />
      </div>

      {/* 2 */}
      <SectionHeading id="model">Model and specification</SectionHeading>
      <TexBlock>{"\\hat y_i = w\\,x_i + b \\qquad\\Longleftrightarrow\\qquad \\hat{\\mathbf y} = A\\boldsymbol\\theta,\\quad A = \\begin{bmatrix} x_1 & 1\\\\ \\vdots & \\vdots \\\\ x_n & 1\\end{bmatrix} \\in \\mathbb R^{n\\times 2},\\; \\boldsymbol\\theta = \\begin{bmatrix} w \\\\ b\\end{bmatrix}"}</TexBlock>
      <div className="prose-lab">
        <p>
          The slope <Tex>w</Tex> is the change in prediction per unit of <Tex>x</Tex>; the intercept <Tex>b</Tex> is the prediction at <Tex>x = 0</Tex>. Four things are worth keeping apart: the <b>function</b> <Tex>{"\\hat y = wx + b"}</Tex>, the <b>objective</b> (mean squared error, below), and two <b>training algorithms</b> that minimize it: a closed-form solve and gradient descent.
        </p>
      </div>
      <SpecTable
        caption="Every quantity in the model. Only the parameters are optimized; everything computed is recomputed from them in each epoch."
        rows={[
          { symbol: "\\mathbf x", name: "feature", shape: "\\mathbb R^{n}", role: "data", how: "given" },
          { symbol: "\\mathbf y", name: "target", shape: "\\mathbb R^{n}", role: "data", how: "given" },
          { symbol: "w,\\ b", name: "slope, intercept", shape: "\\mathbb R^{2}", role: "param", how: <>optimized; gradient descent starts from a chosen <Tex>{"\\boldsymbol\\theta_0"}</Tex> (deterministic, default 0)</> },
          { symbol: "\\hat{\\mathbf y}", name: "predictions", shape: "\\mathbb R^{n}", role: "computed", how: "forward pass" },
          { symbol: "\\mathbf r", name: "residuals ŷ − y", shape: "\\mathbb R^{n}", role: "computed", how: "forward pass" },
          { symbol: "L", name: "loss", shape: "\\mathbb R", role: "computed", how: "forward pass" },
          { symbol: "\\nabla L", name: "gradient", shape: "\\mathbb R^{2}", role: "grad", how: "backward pass (by hand, or autograd)" },
          { symbol: "\\eta,\\ T", name: "learning rate, epochs", shape: "\\mathbb R,\\ \\mathbb N", role: "hyper", how: "chosen before training; not learned" },
        ]}
      />

      {/* 3 */}
      <SectionHeading id="loss">Mean squared error</SectionHeading>
      <TexBlock>{"L(w, b) = \\frac{1}{n}\\sum_{i=1}^{n} r_i^2 = \\frac{1}{n}\\sum_{i=1}^{n} \\big(w x_i + b - y_i\\big)^2 = \\tfrac1n\\lVert A\\boldsymbol\\theta - \\mathbf y\\rVert^2"}</TexBlock>
      <div className="prose-lab">
        <ul>
          <li>
            <Tex>L</Tex> is a convex quadratic in <Tex>{"(w, b)"}</Tex>: its graph is a bowl with a single lowest region, found in closed form or by gradient descent.
          </li>
          <li>Minimizing it is maximum likelihood when the noise is Gaussian (expand below).</li>
          <li>The price: squaring lets large residuals dominate, so outliers have outsized influence.</li>
        </ul>
      </div>
      <Expand title="Derivation: least squares is maximum likelihood under Gaussian noise">
        <p>
          Assume <Tex>{"y_i = w x_i + b + \\varepsilon_i"}</Tex> with independent <Tex>{"\\varepsilon_i \\sim \\mathcal N(0, \\sigma^2)"}</Tex>. The log-likelihood is
        </p>
        <TexBlock>{"\\log p(\\mathbf y\\mid w,b) = -\\frac{n}{2}\\log(2\\pi\\sigma^2) - \\frac{1}{2\\sigma^2}\\sum_{i=1}^n (y_i - w x_i - b)^2."}</TexBlock>
        <p>The first term does not depend on <Tex>{"(w,b)"}</Tex>, so maximizing the likelihood minimizes the sum of squared residuals, and therefore <Tex>L</Tex>.</p>
      </Expand>
      <Figure title="Choose a line: its residuals and their squares make up the loss">
        <LessonFit />
      </Figure>

      {/* 4 */}
      <SectionHeading id="closed-form">Least squares in closed form</SectionHeading>
      <Lead>Setting both partial derivatives to zero gives the normal equations and their solution:</Lead>
      <TexBlock>{"A^\\top A\\,\\boldsymbol\\theta^* = A^\\top \\mathbf y \\qquad\\Longrightarrow\\qquad w^* = \\frac{\\sum_i (x_i - \\bar x)(y_i - \\bar y)}{\\sum_i (x_i - \\bar x)^2} = \\frac{\\operatorname{Cov}(x, y)}{\\operatorname{Var}(x)}, \\qquad b^* = \\bar y - w^*\\bar x"}</TexBlock>
      <div className="prose-lab">
        <p>
          Geometrically, <Tex>{"A\\boldsymbol\\theta^*"}</Tex> is the orthogonal projection of <Tex>{"\\mathbf y"}</Tex> onto the column space of <Tex>A</Tex>: the residual vector is orthogonal to both columns, <Tex>{"A^\\top \\mathbf r = \\mathbf 0"}</Tex>.
        </p>
        <p>
          <b>Singular case.</b> <Tex>{"A^\\top A"}</Tex> is invertible iff <Tex>{"\\operatorname{Var}(x) > 0"}</Tex>. If every <Tex>{"x_i"}</Tex> is equal, every line through <Tex>{"(\\bar x, \\bar y)"}</Tex> fits equally well; <code>np.linalg.lstsq</code> (and this site&apos;s implementation) then returns the solution of smallest norm.
        </p>
      </div>
      <Expand title="Derivation of the normal equations">
        <p>
          With <Tex>{"L(\\boldsymbol\\theta) = \\tfrac1n\\lVert A\\boldsymbol\\theta - \\mathbf y\\rVert^2"}</Tex>, the gradient is <Tex>{"\\nabla L(\\boldsymbol\\theta) = \\tfrac{2}{n} A^\\top (A\\boldsymbol\\theta - \\mathbf y)"}</Tex>. Setting it to zero gives <Tex>{"A^\\top A\\boldsymbol\\theta = A^\\top\\mathbf y"}</Tex>. The second row reads <Tex>{"\\sum_i (w x_i + b - y_i) = 0"}</Tex>, i.e. <Tex>{"b = \\bar y - w\\bar x"}</Tex>; substituting into the first row gives the covariance formula.
        </p>
        <p>Libraries solve the system with QR or SVD (scikit-learn calls <code>scipy.linalg.lstsq</code>) rather than forming the inverse, which is numerically safer.</p>
      </Expand>

      {/* 5 */}
      <SectionHeading id="gradient-descent">Gradient descent</SectionHeading>
      <Lead>
        Most models have no closed form. Gradient descent needs only the gradient: start somewhere and step against it. Differentiating <Tex>L</Tex>,
      </Lead>
      <TexBlock>{"\\frac{\\partial L}{\\partial w} = \\frac{2}{n}\\sum_i r_i x_i,\\qquad \\frac{\\partial L}{\\partial b} = \\frac{2}{n}\\sum_i r_i, \\qquad \\boldsymbol\\theta_{t+1} = \\boldsymbol\\theta_t - \\eta\\,\\nabla L(\\boldsymbol\\theta_t)."}</TexBlock>
      <LinRegPipelineDiagram />
      <div className="prose-lab">
        <ol className="list-decimal pl-5">
          <li>
            <b>Initialize</b> <Tex>{"\\boldsymbol\\theta_0"}</Tex>. With a stable <Tex>η</Tex> and <Tex>{"\\operatorname{Var}(x) > 0"}</Tex> the minimum is unique and every start reaches it; the start only changes how many steps it takes.
          </li>
          <li>
            <b>Forward:</b> <Tex>{"\\hat{\\mathbf y}"}</Tex> and <Tex>{"\\mathbf r"}</Tex> for all <Tex>n</Tex> samples, then <Tex>L</Tex>.
          </li>
          <li>
            <b>Backward:</b> <Tex>{"\\nabla L"}</Tex>, written by hand above. PyTorch obtains the same two numbers by reverse-mode automatic differentiation of the recorded forward computation (<code>loss.backward()</code>).
          </li>
          <li>
            <b>Update</b> both parameters, then repeat for <Tex>T</Tex> epochs. There is no validation set here: the goal is to minimize the training loss, not to estimate prediction error.
          </li>
        </ol>
        <p>
          Every gradient here uses all <Tex>n</Tex> samples (full batch), so one iteration is one epoch. With mini-batches of size <Tex>B</Tex>, an epoch would consist of <Tex>{"\\lceil n/B \\rceil"}</Tex> iterations, each with a noisy estimate of <Tex>{"\\nabla L"}</Tex>.
        </p>
      </div>
      <Figure title="Gradient descent on the exact loss surface">
        <LessonGD />
      </Figure>

      {/* 6 */}
      <SectionHeading id="numerical-example">One step by hand</SectionHeading>
      <Lead>
        Three points <Tex>{"\\mathbf x = (0, 1, 2)"}</Tex>, <Tex>{"\\mathbf y = (1, 2, 6)"}</Tex>, start <Tex>{"\\boldsymbol\\theta_0 = (0, 0)"}</Tex>, learning rate <Tex>{`\\eta = ${EXAMPLE_LR}`}</Tex>.
      </Lead>
      <TexBlock>{`\\begin{aligned}
\\hat{\\mathbf y} &= (0, 0, 0), \\qquad \\mathbf r = \\hat{\\mathbf y} - \\mathbf y = (${ex.r.join(",\\ ")}) \\\\
L(\\boldsymbol\\theta_0) &= \\tfrac13(1 + 4 + 36) = ${v(ex.L0)} \\\\
\\tfrac{\\partial L}{\\partial w} &= \\tfrac23\\big(0\\cdot(-1) + 1\\cdot(-2) + 2\\cdot(-6)\\big) = ${v(ex.dw)} \\\\
\\tfrac{\\partial L}{\\partial b} &= \\tfrac23(-1-2-6) = ${v(ex.db)} \\\\
w_1 &= 0 - ${EXAMPLE_LR}\\cdot(${v(ex.dw)}) = ${v(ex.w1)}, \\qquad b_1 = 0 - ${EXAMPLE_LR}\\cdot(${v(ex.db)}) = ${v(ex.b1)} \\\\
L(\\boldsymbol\\theta_1) &= ${v(ex.L1)}
\\end{aligned}`}</TexBlock>
      <div className="prose-lab">
        <p>
          Both partial derivatives are negative, so both parameters increase, and the loss drops from {fmt(ex.L0, 2)} to {fmt(ex.L1, 2)}. The closed form gives <Tex>{`w^* = ${v(ex.opt.w, 1)},\\ b^* = ${v(ex.opt.b, 1)},\\ L^* = ${v(ex.opt.loss, 1)}`}</Tex>; gradient descent approaches it only if <Tex>{`\\eta < 2/\\lambda_{\\max} = ${v(ex.stab.criticalLR, 3)}`}</Tex>, as the next section shows. These numbers are computed by the same code as the figures.
        </p>
      </div>

      {/* 7 */}
      <SectionHeading id="stability">Learning rate and geometry</SectionHeading>
      <Callout title="The learning rate has a hard limit">
        On this loss, gradient descent converges for every start if and only if <Tex>{"0 < \\eta < 2/\\lambda_{\\max}(H)"}</Tex>, where <Tex>{"H = \\tfrac{2}{n}A^\\top A"}</Tex> is the (constant) Hessian. At <Tex>{"\\eta = 2/\\lambda_{\\max}"}</Tex> the error along the steepest direction flips sign without shrinking; above it, it grows geometrically until the numbers overflow. Speed is governed by the condition number <Tex>{"\\kappa = \\lambda_{\\max}/\\lambda_{\\min}"}</Tex>.
      </Callout>
      <Expand title="Why: the error evolves linearly">
        <p>
          Because <Tex>L</Tex> is quadratic, <Tex>{"\\nabla L(\\boldsymbol\\theta) = H(\\boldsymbol\\theta - \\boldsymbol\\theta^*)"}</Tex>. With error <Tex>{"\\mathbf e_t = \\boldsymbol\\theta_t - \\boldsymbol\\theta^*"}</Tex>:
        </p>
        <TexBlock>{"\\mathbf e_{t+1} = (I - \\eta H)\\,\\mathbf e_t \\quad\\Rightarrow\\quad \\mathbf e_t = (I-\\eta H)^t\\,\\mathbf e_0."}</TexBlock>
        <p>
          In the eigenbasis of <Tex>H</Tex>, each component is multiplied by <Tex>{"1 - \\eta\\lambda_k"}</Tex> per step. All shrink iff <Tex>{"|1-\\eta\\lambda_k| < 1"}</Tex> for every <Tex>k</Tex>, i.e. <Tex>{"\\eta < 2/\\lambda_{\\max}"}</Tex>. For <Tex>{"\\eta \\le 1/\\lambda_{\\max}"}</Tex> every factor is non-negative and the path never overshoots; between <Tex>{"1/\\lambda_{\\max}"}</Tex> and <Tex>{"2/\\lambda_{\\max}"}</Tex> the steep component alternates in sign while shrinking (zig-zag). The slowest component shrinks by <Tex>{"1-\\eta\\lambda_{\\min}"}</Tex> per step; the best fixed step <Tex>{"\\eta = 2/(\\lambda_{\\min}+\\lambda_{\\max})"}</Tex> gives the rate <Tex>{"(\\kappa-1)/(\\kappa+1)"}</Tex>, so elongated bowls converge slowly.
        </p>
      </Expand>
      <div className="prose-lab">
        <p>
          <b>Centering.</b> Here <Tex>{"H = 2\\begin{bmatrix}\\overline{x^2} & \\bar x \\\\ \\bar x & 1\\end{bmatrix}"}</Tex>. When <Tex>{"\\bar x \\neq 0"}</Tex>, <Tex>w</Tex> and <Tex>b</Tex> are coupled and the level sets are tilted ellipses. Replacing <Tex>{"x_i"}</Tex> by <Tex>{"x_i - \\bar x"}</Tex> makes <Tex>H</Tex> diagonal, <Tex>{"\\operatorname{diag}(2\\operatorname{Var}(x),\\ 2)"}</Tex>; it changes the meaning of <Tex>b</Tex> (prediction at <Tex>{"\\bar x"}</Tex>) but not the fitted line. Centering never increases <Tex>κ</Tex> (both matrices have determinant <Tex>{"4\\operatorname{Var}(x)"}</Tex>, and centering removes <Tex>{"2\\bar x^2"}</Tex> from the trace), and it helps most when <Tex>{"|\\bar x|"}</Tex> is large relative to the spread of <Tex>x</Tex> (exercise 4).
        </p>
        <p>
          On real data the effect can be dramatic. For the <Link href="/labs/linear-regression#real-data">diabetes data</Link> (BMI in kg/m², mean {fmt(real.data.x.reduce((a, b) => a + b, 0) / real.data.x.length, 1)}), <Tex>{`\\kappa = ${texNum(rawStab.condition, 0)}`}</Tex> on the raw feature and <Tex>{`\\kappa = ${texNum(cenStab.condition, 1)}`}</Tex> after centering.
        </p>
      </div>
      <TryIt href="/labs/linear-regression#compare">Predict which of two learning rates reaches the minimum first, then run both from the same start and compare.</TryIt>

      {/* 8 */}
      <SectionHeading id="limitations">Assumptions and failure cases</SectionHeading>
      <div className="prose-lab">
        <ul>
          <li>
            <b>Linearity.</b> If <Tex>{"\\mathbb E[y\\mid x]"}</Tex> is curved, least squares still returns the best line, but the residuals show structure (a U-shape). Remedy: add features such as <Tex>{"x^2"}</Tex> (still linear in the parameters) or use a nonlinear model.
          </li>
          <li>
            <b>Outliers.</b> Squared loss lets one extreme point move the whole line. Robust losses (Huber, absolute error) grow only linearly in the residual.
          </li>
          <li>
            <b>Independent, constant-variance noise.</b> Needed for standard errors and confidence intervals, not for computing the fit.
          </li>
          <li>
            <b>Extrapolation.</b> Nothing guarantees the line holds outside the observed range of <Tex>x</Tex>.
          </li>
          <li>
            <b>Association, not causation.</b> <Tex>w</Tex> describes how <Tex>y</Tex> varies with <Tex>x</Tex> in these data; a confounder can produce any slope.
          </li>
        </ul>
        <p>
          Summary statistics hide all of these. Anscombe&apos;s quartet has four datasets with nearly identical <Tex>w^*</Tex>, <Tex>b^*</Tex> and correlation; one is curved, one has an outlier and one is driven by a single point. Plot the residuals.
        </p>
      </div>
      <TryIt href="/labs/linear-regression#failure-cases">Add an outlier or a curved ground truth and watch the fitted line and the residual plot react.</TryIt>

      {/* 9 */}
      <SectionHeading id="implementation">Implementation</SectionHeading>
      <Lead>The Code Lab runs three implementations of this model on the same seeded data and records every step for inspection.</Lead>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-left text-[14px]">
          <thead className="border-b border-line text-[12px] text-fg-3">
            <tr>
              <th className="py-2 pr-4 font-medium">Version</th>
              <th className="py-2 pr-4 font-medium">Gradient computed by</th>
              <th className="py-2 pr-4 font-medium">What you can inspect</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/linear-regression?framework=numpy">
                  NumPy
                </Link>
              </td>
              <td className="py-2.5 pr-4">The hand-derived formula</td>
              <td className="py-2.5 pr-4">Every operation: forward, loss, gradient, update</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/linear-regression?framework=pytorch">
                  PyTorch
                </Link>
              </td>
              <td className="py-2.5 pr-4">
                Autograd (<code className={code}>loss.backward()</code>)
              </td>
              <td className="py-2.5 pr-4">
                <code className={code}>.grad</code> after backward, parameters after <code className={code}>optimizer.step()</code>; float32
              </td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/linear-regression?framework=sklearn">
                  scikit-learn
                </Link>
              </td>
              <td className="py-2.5 pr-4">No gradient: a direct least-squares solve</td>
              <td className="py-2.5 pr-4">
                Only <code className={code}>coef_</code>, <code className={code}>intercept_</code>, <code className={code}>rank_</code>, <code className={code}>singular_</code>; <code className={code}>.fit()</code> internals are not traced
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-[14px] text-fg-3">The whole NumPy training loop is seven lines; the Code Lab shows and executes it instead of repeating it here.</p>

      {/* 10 */}
      <SectionHeading id="exercises">Exercises</SectionHeading>
      <ol className="mt-2">
        <Exercise
          n={1}
          solution={
            <>
              <p>
                <Tex>{"\\bar x = 1,\\ \\bar y = 3"}</Tex>. <Tex>{"\\sum (x_i-\\bar x)(y_i-\\bar y) = (-1)(-2) + 0 + (1)(2) = 4"}</Tex>, <Tex>{"\\sum (x_i - \\bar x)^2 = 2"}</Tex>.
              </p>
              <p>
                So <Tex>{"w^* = 2,\\ b^* = 3 - 2\\cdot 1 = 1"}</Tex>, and <Tex>{"L^* = 0"}</Tex>: the points lie exactly on <Tex>{"y = 2x + 1"}</Tex>.
              </p>
            </>
          }
        >
          <p>
            Compute <Tex>w^*</Tex>, <Tex>b^*</Tex> and <Tex>L^*</Tex> by hand for <Tex>{"x = (0, 1, 2)"}</Tex>, <Tex>{"y = (1, 3, 5)"}</Tex>.
          </p>
        </Exercise>
        <Exercise
          n={2}
          solution={
            <p>
              At the optimum <Tex>{"\\partial L/\\partial b = \\tfrac{2}{n}\\sum_i r_i = 0"}</Tex>, so <Tex>{"\\sum_i r_i = 0"}</Tex>. Without an intercept there is no such equation, and the residuals need not sum to zero.
            </p>
          }
        >
          <p>Show that the least-squares residuals sum to zero when the model has an intercept. What changes without one?</p>
        </Exercise>
        <Exercise
          n={3}
          solution={
            <>
              <p>
                With <Tex>{"\\bar x \\approx 2,\\ \\overline{x^2} \\approx 16/3"}</Tex>: <Tex>{"H \\approx 2\\begin{bmatrix}16/3 & 2\\\\ 2 & 1\\end{bmatrix}"}</Tex>, trace <Tex>{"\\approx 12.67"}</Tex>, determinant <Tex>{"\\approx 5.33"}</Tex>.
              </p>
              <p>
                <Tex>{"\\lambda_{\\max} \\approx 12.23,\\ \\lambda_{\\min} \\approx 0.44"}</Tex>, so <Tex>{"\\eta_{\\text{crit}} = 2/\\lambda_{\\max} \\approx 0.164"}</Tex> and <Tex>{"\\kappa \\approx 28"}</Tex>. Compare with the values the playground reports for a large <Tex>n</Tex>.
              </p>
            </>
          }
        >
          <p>
            For <Tex>{"x_i \\sim \\mathcal U(0, 4)"}</Tex> and large <Tex>n</Tex>, estimate the largest stable learning rate and the condition number.
          </p>
        </Exercise>
        <Exercise
          n={4}
          solution={
            <>
              <p>
                After centering, <Tex>{"\\bar x = 0"}</Tex> so <Tex>{"H = \\operatorname{diag}(2\\operatorname{Var}(x),\\, 2)"}</Tex>. For <Tex>{"\\mathcal U(0,4)"}</Tex>, <Tex>{"\\operatorname{Var}(x) = 4/3"}</Tex>, so <Tex>{"\\kappa = 4/3"}</Tex> instead of <Tex>{"\\approx 28"}</Tex>, and <Tex>{"\\eta_{\\text{crit}} = 0.75"}</Tex>.
              </p>
              <p>
                Centering does not always help: for <Tex>{"x_i \\sim \\mathcal U(-a, a)"}</Tex> the feature is already centered. And if <Tex>{"\\operatorname{Var}(x)"}</Tex> is far from 1, the centered <Tex>H</Tex> is still ill-conditioned (<Tex>{"\\kappa = \\max(\\operatorname{Var}(x), 1)/\\min(\\operatorname{Var}(x), 1)"}</Tex>); standardizing, <Tex>{"x \\leftarrow (x - \\bar x)/s_x"}</Tex>, gives <Tex>{"\\kappa = 1"}</Tex>.
              </p>
            </>
          }
        >
          <p>Explain why centering the feature speeds up gradient descent for the data in exercise 3, and compute the new condition number. When does centering alone not help?</p>
        </Exercise>
      </ol>
    </LessonLayout>
  );
}

import type { Metadata } from "next";
import Link from "next/link";
import { DatasetCard } from "@/components/data/DatasetCard";
import { Tex, TexBlock } from "@/components/math/Tex";
import { Exercise, Figure, Lead, LessonLayout, SpecTable, TryIt } from "@/components/ui/lesson";
import { Callout, Expand, SectionHeading } from "@/components/ui/primitives";
import { BC_2D, breastCancer } from "@/lib/data/real";
import { fmt, texNum } from "@/lib/format";
import { newton } from "@/lib/ml/logreg";
import { LogRegPipelineDiagram } from "@/labs/logistic-regression/diagrams";
import { EXAMPLE, exampleStep } from "@/labs/logistic-regression/example";
import { LossGradientComparison } from "@/labs/logistic-regression/explorers";
import { LessonBoundary, LessonSigmoid, LessonThreshold } from "@/labs/logistic-regression/LessonWidgets";
import { breastCancerFits } from "@/labs/logistic-regression/realData";

export const metadata: Metadata = {
  title: "Logistic Regression",
  description: "The sigmoid and log-odds, cross-entropy, gradient descent, held-out evaluation, thresholds, calibration and failure cases.",
};

const link = "text-accent underline underline-offset-2";
const code = "font-mono text-[13px]";

/** p(malignant | mean radius), fitted on all 569 tumours (build time). */
function radiusFit() {
  const { X, y } = breastCancer([BC_2D[0]]);
  const m = newton({ X, y }).model;
  return { w: m.w[0], b: m.b, mid: -m.b / m.w[0] };
}

export default function LogisticRegressionLesson() {
  const bc2 = breastCancer(BC_2D);
  const [two, all, unpen] = breastCancerFits();
  const rf = radiusFit();
  const ex = exampleStep();
  const v = (x: number, d = 4) => texNum(x, d);
  const nTr = all.split.train.y.length;
  const nTe = all.split.test.y.length;

  return (
    <LessonLayout
      topic="logistic-regression"
      prerequisites="linear regression (gradient descent), the logarithm, basic probability · about 40 minutes"
      next={
        <>
          <Link href="/learn/machine-learning/linear-regression" className="text-fg-2 hover:text-fg">
            ← Linear regression
          </Link>
          <Link href="/learn/machine-learning/k-means" className="text-fg-2 hover:text-fg">
            K-Means clustering →
          </Link>
        </>
      }
    >
      {/* 1 */}
      <SectionHeading id="problem">Problem and data</SectionHeading>
      <Lead>
        Predict a binary label <Tex>{"y \\in \\{0, 1\\}"}</Tex> from features <Tex>{"\\mathbf x"}</Tex>, and say how sure the prediction is. Logistic regression outputs a <b className="font-medium text-fg">probability</b> <Tex>{"p(y = 1 \\mid \\mathbf x)"}</Tex>. A decision such as &ldquo;refer for biopsy&rdquo; is made afterwards, by comparing that probability with a threshold.
      </Lead>
      <div className="prose-lab">
        <p>
          One sample is a row <Tex>{"\\mathbf x_i \\in \\mathbb R^d"}</Tex> of the feature matrix <Tex>{"X \\in \\mathbb R^{n\\times d}"}</Tex> with its label <Tex>{"y_i"}</Tex>. The running example is a real diagnostic dataset: features of cell nuclei measured on images of breast-mass aspirates, labelled malignant (1) or benign (0). The figures use two of its 30 features:
        </p>
      </div>
      <div className="my-4">
        <DatasetCard spec={bc2.spec} columns={["mean radius", "mean texture", "y"]} rows={bc2.X.map((r, i) => [r[0], r[1], bc2.y[i]])} />
      </div>

      {/* 2 */}
      <SectionHeading id="model">Model and specification</SectionHeading>
      <TexBlock>{"z_i = \\mathbf w^\\top \\mathbf x_i + b,\\qquad p_i = \\sigma(z_i) = \\frac{1}{1 + e^{-z_i}},\\qquad \\hat y_i = [\\,p_i \\ge t\\,] \\qquad\\Longleftrightarrow\\qquad \\mathbf z = X\\mathbf w + b,\\ \\ \\mathbf p = \\sigma(\\mathbf z)"}</TexBlock>
      <div className="prose-lab">
        <p>
          Four things are kept apart: the <b>function</b> <Tex>{"\\mathbf x \\mapsto \\sigma(\\mathbf w^\\top\\mathbf x + b)"}</Tex>, the <b>objective</b> (cross-entropy), the <b>training algorithm</b> (gradient descent here, Newton or L-BFGS in libraries), and the <b>decision rule</b> <Tex>{"p \\ge t"}</Tex>, which is not learned at all.
        </p>
      </div>
      <SpecTable
        caption="Every quantity in the model. Only w and b are optimized. The threshold is chosen after training, from the costs of the two kinds of error."
        rows={[
          { symbol: "X", name: "features (standardized)", shape: "\\mathbb R^{n\\times d}", role: "data", how: "given; scaled with training-set statistics" },
          { symbol: "\\mathbf y", name: "labels", shape: "\\{0,1\\}^{n}", role: "data", how: "given" },
          { symbol: "\\mathbf w,\\ b", name: "weights, intercept", shape: "\\mathbb R^{d},\\ \\mathbb R", role: "param", how: "optimized, starting from 0" },
          { symbol: "\\mathbf z", name: "logits (log-odds)", shape: "\\mathbb R^{n}", role: "computed", how: "forward pass" },
          { symbol: "\\mathbf p", name: "probabilities", shape: "(0,1)^{n}", role: "computed", how: "forward pass" },
          { symbol: "L", name: "cross-entropy (+ penalty)", shape: "\\mathbb R", role: "computed", how: "forward pass" },
          { symbol: "\\nabla L", name: "gradient", shape: "\\mathbb R^{d+1}", role: "grad", how: "backward pass (formula, or autograd)" },
          { symbol: "\\eta,\\ T,\\ \\lambda", name: "learning rate, epochs, L2 penalty", shape: "\\mathbb R,\\ \\mathbb N,\\ \\mathbb R", role: "hyper", how: "chosen before training" },
          { symbol: "t", name: "decision threshold", shape: "(0,1)", role: "hyper", how: "chosen after training, on held-out data" },
        ]}
      />

      {/* 3 */}
      <SectionHeading id="sigmoid">Sigmoid and log-odds</SectionHeading>
      <TexBlock>{"\\sigma(z) = \\frac{1}{1+e^{-z}},\\qquad \\sigma(-z) = 1 - \\sigma(z),\\qquad \\sigma'(z) = \\sigma(z)\\big(1-\\sigma(z)\\big),\\qquad \\sigma^{-1}(p) = \\log\\frac{p}{1-p}."}</TexBlock>
      <div className="prose-lab">
        <p>
          The inverse of <Tex>σ</Tex> is the <b>log-odds</b>. The model therefore says that the log-odds of <Tex>{"y = 1"}</Tex> are linear in the features: <Tex>{"\\log\\frac{p}{1-p} = \\mathbf w^\\top\\mathbf x + b"}</Tex>. Increasing <Tex>{"x_j"}</Tex> by one unit adds <Tex>{"w_j"}</Tex> to the log-odds, i.e. multiplies the odds by <Tex>{"e^{w_j}"}</Tex>, whatever the other features are. The decision boundary <Tex>{"p = t"}</Tex> is the hyperplane <Tex>{"\\mathbf w^\\top\\mathbf x + b = \\log\\frac{t}{1-t}"}</Tex>.
        </p>
        <p>
          Fitted on all 569 tumours with mean radius alone, <Tex>{`w^* = ${v(rf.w, 3)}`}</Tex>: each unit of radius multiplies the odds of malignancy by <Tex>{`e^{w^*} = ${v(Math.exp(rf.w), 2)}`}</Tex>. The probability crosses ½ at a radius of {fmt(rf.mid, 1)}.
        </p>
      </div>
      <Figure title="One feature: the probability curve, and the straight line behind it">
        <LessonSigmoid />
      </Figure>
      <Expand title="Implementation detail: evaluating σ without overflow">
        <p>
          For <Tex>{"z = -800"}</Tex>, <Tex>{"e^{-z}"}</Tex> overflows. The site evaluates <Tex>{"1/(1+e^{-z})"}</Tex> for <Tex>{"z \\ge 0"}</Tex> and <Tex>{"e^{z}/(1+e^{z})"}</Tex> otherwise, so that only <Tex>{"e^{-|z|}"}</Tex> is ever computed. The loss is computed from <Tex>z</Tex> directly, never from a rounded <Tex>p</Tex> (next section).
        </p>
      </Expand>

      {/* 4 */}
      <SectionHeading id="loss">Cross-entropy</SectionHeading>
      <Lead>Treat each label as a coin flip with probability <Tex>{"p_i"}</Tex>, and choose the parameters that make the observed labels most likely. The negative log-likelihood per sample is the cross-entropy:</Lead>
      <TexBlock>{"\\ell(z, y) = -\\big[\\,y\\log\\sigma(z) + (1-y)\\log(1-\\sigma(z))\\,\\big] = \\log(1 + e^{z}) - y\\,z,\\qquad L(\\mathbf w, b) = \\frac1n\\sum_{i=1}^n \\ell(z_i, y_i) + \\frac\\lambda2\\lVert\\mathbf w\\rVert^2"}</TexBlock>
      <div className="prose-lab">
        <ul>
          <li>A confident wrong prediction is expensive: for <Tex>{"y = 1"}</Tex>, <Tex>{"\\ell \\approx -z"}</Tex> when <Tex>{"z \\ll 0"}</Tex>. A confident right one costs almost nothing.</li>
          <li>
            <Tex>L</Tex> is convex in <Tex>{"(\\mathbf w, b)"}</Tex>: its Hessian <Tex>{"\\tfrac1n\\tilde X^\\top S\\tilde X + \\lambda I_{\\mathbf w}"}</Tex> with <Tex>{"S = \\operatorname{diag}(p_i(1-p_i))"}</Tex> is positive semi-definite. With <Tex>{"\\lambda > 0"}</Tex> it is strictly convex and has exactly one minimizer.
          </li>
          <li>
            The right-hand form <Tex>{"\\log(1+e^z) - yz"}</Tex> is what the code evaluates (<code className={code}>np.logaddexp(0, z) - y * z</code>, PyTorch&apos;s <code className={code}>BCEWithLogitsLoss</code>). It stays finite where <Tex>{"\\log\\sigma(z)"}</Tex> would be <Tex>{"\\log 0"}</Tex>.
          </li>
        </ul>
      </div>
      <Expand title="Derivation: from the Bernoulli likelihood to the gradient">
        <p>
          <Tex>{"p(y_i\\mid\\mathbf x_i) = p_i^{y_i}(1-p_i)^{1-y_i}"}</Tex>, so <Tex>{"-\\log p(y_i\\mid \\mathbf x_i) = \\ell(z_i, y_i)"}</Tex>. Using <Tex>{"\\log\\sigma(z) = z - \\log(1+e^z)"}</Tex> and <Tex>{"\\log(1-\\sigma(z)) = -\\log(1+e^z)"}</Tex> gives the right-hand form. Differentiating:
        </p>
        <TexBlock>{"\\frac{\\partial\\ell}{\\partial z} = \\frac{e^z}{1+e^z} - y = \\sigma(z) - y = p - y \\quad\\Longrightarrow\\quad \\nabla_{\\mathbf w} L = \\tfrac1n X^\\top(\\mathbf p - \\mathbf y) + \\lambda\\mathbf w,\\qquad \\frac{\\partial L}{\\partial b} = \\tfrac1n\\textstyle\\sum_i (p_i - y_i)."}</TexBlock>
      </Expand>
      <div className="prose-lab">
        <p>
          <b>Why not squared error?</b> Minimizing <Tex>{"(\\sigma(z) - y)^2"}</Tex> gives a loss that is not convex in <Tex>{"\\mathbf w"}</Tex>. Its gradient also carries an extra factor <Tex>{"\\sigma(z)(1-\\sigma(z))"}</Tex>, which vanishes exactly when the model is confidently wrong, so those samples barely move the parameters. Cross-entropy cancels that factor:
        </p>
      </div>
      <Figure title="Gradient with respect to the logit, for a positive sample">
        <LossGradientComparison />
      </Figure>

      {/* 5 */}
      <SectionHeading id="gradient-descent">Gradient descent</SectionHeading>
      <Lead>
        Setting <Tex>{"\\nabla L = 0"}</Tex> gives equations that are nonlinear in <Tex>{"\\mathbf w"}</Tex> (they contain <Tex>{"\\sigma(X\\mathbf w + b)"}</Tex>), so unlike least squares there is no closed form. The gradient has the same shape as in linear regression, with the residual <Tex>{"\\mathbf p - \\mathbf y"}</Tex>:
      </Lead>
      <LogRegPipelineDiagram />
      <div className="prose-lab">
        <ol className="list-decimal pl-5">
          <li>
            <b>Initialize</b> <Tex>{"\\mathbf w = 0,\\ b = 0"}</Tex>: every probability starts at ½ and <Tex>{"L = \\log 2"}</Tex>. Because <Tex>L</Tex> is convex, the start does not change where gradient descent ends up, only how long it takes.
          </li>
          <li>
            <b>Forward:</b> <Tex>{"\\mathbf z = X\\mathbf w + b"}</Tex>, <Tex>{"\\mathbf p = \\sigma(\\mathbf z)"}</Tex>, then <Tex>L</Tex>.
          </li>
          <li>
            <b>Backward:</b> <Tex>{"\\nabla L"}</Tex> from the formula above. PyTorch gets the same numbers from <code className={code}>loss.backward()</code>.
          </li>
          <li>
            <b>Update</b> <Tex>{"\\boldsymbol\\theta \\leftarrow \\boldsymbol\\theta - \\eta\\nabla L"}</Tex> and repeat for <Tex>T</Tex> epochs (full batch: one iteration per epoch).
          </li>
        </ol>
        <p>
          <b>Step size.</b> Since <Tex>{"p(1-p) \\le \\tfrac14"}</Tex>, the Hessian is at most <Tex>{"\\tfrac14\\cdot\\tfrac1n\\tilde X^\\top\\tilde X + \\lambda I"}</Tex>. Any <Tex>η</Tex> below 2 divided by that matrix&apos;s largest eigenvalue decreases the loss at every step. This is a sufficient condition, not the sharp limit of the quadratic case. Standardized features keep that eigenvalue near <Tex>{"\\tfrac14(1 + \\text{correlation})"}</Tex>, which is why <Tex>{"\\eta = 0.5"}</Tex> or more works here.
        </p>
      </div>
      <Figure title="The decision line during gradient descent">
        <LessonBoundary />
      </Figure>
      <Expand title="What libraries do instead: Newton's method and L-BFGS">
        <p>
          Newton&apos;s method uses the Hessian: <Tex>{"\\boldsymbol\\theta \\leftarrow \\boldsymbol\\theta - H^{-1}\\nabla L"}</Tex>. For logistic regression each step is a weighted least-squares problem (IRLS), and it converges in a handful of iterations. The site uses it as the reference optimum <Tex>{"L^*"}</Tex>. scikit-learn&apos;s default solver, L-BFGS, builds an approximation of <Tex>{"H^{-1}"}</Tex> from recent gradients. It stops when the gradient is below <code className={code}>tol = 1e-4</code>, so its coefficients agree with the exact optimum to about three decimals, not to machine precision (the Code Lab measures this).
        </p>
      </Expand>

      {/* 6 */}
      <SectionHeading id="numerical-example">One step by hand</SectionHeading>
      <Lead>
        Three points <Tex>{`\\mathbf x = (${EXAMPLE.x.join(", ")})`}</Tex>, <Tex>{`\\mathbf y = (${EXAMPLE.y.join(", ")})`}</Tex>, start <Tex>{"w = b = 0"}</Tex>, learning rate <Tex>{`\\eta = ${EXAMPLE.lr}`}</Tex>.
      </Lead>
      <TexBlock>{`\\begin{aligned}
\\mathbf z &= (0, 0, 0),\\qquad \\mathbf p = (\\tfrac12, \\tfrac12, \\tfrac12),\\qquad \\mathbf p - \\mathbf y = (\\tfrac12, -\\tfrac12, -\\tfrac12) \\\\
L(\\boldsymbol\\theta_0) &= \\log 2 = ${v(ex.L0)} \\\\
\\tfrac{\\partial L}{\\partial w} &= \\tfrac13\\big(\\tfrac12\\cdot(-1) - \\tfrac12\\cdot 0 - \\tfrac12\\cdot 2\\big) = -\\tfrac12, \\qquad \\tfrac{\\partial L}{\\partial b} = \\tfrac13\\big(\\tfrac12 - \\tfrac12 - \\tfrac12\\big) = -\\tfrac16 \\\\
w_1 &= \\tfrac12,\\qquad b_1 = \\tfrac16,\\qquad \\mathbf z_1 = (-\\tfrac13,\\ \\tfrac16,\\ \\tfrac76),\\qquad L(\\boldsymbol\\theta_1) = ${v(ex.L1)}
\\end{aligned}`}</TexBlock>
      <div className="prose-lab">
        <p>
          Both partial derivatives are negative, so <Tex>w</Tex> and <Tex>b</Tex> increase. The first point (<Tex>{"y=0"}</Tex>) moves to <Tex>{`p = ${v(1 / (1 + Math.exp(1 / 3)), 3)}`}</Tex> and the other two above ½. These numbers are computed by the site&apos;s implementation and tested in exact fractions.
        </p>
      </div>

      {/* 7 */}
      <SectionHeading id="evaluation">Evaluation and thresholds</SectionHeading>
      <Lead>A classifier must be judged on data it was not trained on, and its probabilities and its decisions are judged separately.</Lead>
      <div className="prose-lab">
        <p>
          <b>Split before anything is learned.</b> The Breast Cancer data are split once, stratified (both parts keep the {fmt((100 * 212) / 569, 1)}% malignant rate) with a fixed seed: {nTr} training and {nTe} test tumours. The scaler&apos;s means and standard deviations are computed from the training rows and then applied to the test rows. Computing them on all rows would let the test set influence training (<b>leakage</b>), and its error would no longer estimate error on new patients.
        </p>
        <p>
          <b>Decisions.</b> At threshold <Tex>t</Tex>, the confusion matrix counts true and false positives and negatives. <b>Recall</b> <Tex>{"\\mathrm{TP}/(\\mathrm{TP}+\\mathrm{FN})"}</Tex> is the fraction of malignant tumours found. <b>Precision</b> <Tex>{"\\mathrm{TP}/(\\mathrm{TP}+\\mathrm{FP})"}</Tex> is the fraction of alarms that are real. Lowering <Tex>t</Tex> raises recall and lowers precision. If a missed malignancy costs <Tex>{"c_{\\mathrm{FN}}"}</Tex> and a false alarm <Tex>{"c_{\\mathrm{FP}}"}</Tex>, and <Tex>p</Tex> is calibrated, the expected cost is smallest at <Tex>{"t = c_{\\mathrm{FP}}/(c_{\\mathrm{FP}} + c_{\\mathrm{FN}})"}</Tex> (exercise 4). The threshold is a decision about costs, not a property of the model.
        </p>
        <p>
          <b>Ranking and probabilities.</b> The <b>ROC curve</b> plots recall against the false-positive rate over all thresholds. Its area (AUC) is the probability that a random malignant tumour gets a higher score than a random benign one. <b>Calibration</b> asks whether, among tumours given <Tex>{"p \\approx 0.8"}</Tex>, about 80% are malignant. The reliability diagram shows this per bin, and the Brier score <Tex>{"\\tfrac1n\\sum(p_i - y_i)^2"}</Tex> summarizes it.
        </p>
      </div>
      <div className="my-4 overflow-x-auto">
        <table className="w-full text-left text-[13.5px] tabular-nums">
          <caption className="mb-1 text-left text-[12.5px] text-fg-3">Same split, L2 penalty with scikit-learn&apos;s default C = 1, metrics on the {nTe} test tumours at t = ½. Computed by the site (in agreement with scikit-learn to 1e-6, tested).</caption>
          <thead className="border-b border-line text-[12px] text-fg-3">
            <tr>
              {["features", "accuracy", "recall", "AUC", "Brier", "test log-loss"].map((h) => (
                <th key={h} className="py-1.5 pr-4 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {[two, all].map((f) => (
              <tr key={f.label}>
                <td className="py-1.5 pr-4">{f.label}</td>
                <td className="py-1.5 pr-4 font-mono">{fmt(f.accuracy, 3)}</td>
                <td className="py-1.5 pr-4 font-mono">{fmt(f.recall, 3)}</td>
                <td className="py-1.5 pr-4 font-mono">{fmt(f.auc, 4)}</td>
                <td className="py-1.5 pr-4 font-mono">{fmt(f.brier, 4)}</td>
                <td className="py-1.5 pr-4 font-mono">{fmt(f.testLogLoss, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Figure title="Choose a threshold for the two-feature model (113 test tumours)">
        <LessonThreshold />
      </Figure>
      <Callout title="Choosing t on the test set spends the test set">
        The explorer moves <Tex>t</Tex> on the test rows so you can see the trade-off. In a real study, choose <Tex>t</Tex> (and λ) on a validation split or by cross-validation, and report the test metrics once, for the final choice. With only {nTe} test tumours ({all.split.test.y.filter((y) => y === 1).length} malignant), one missed malignancy changes recall by {fmt(100 / all.split.test.y.filter((y) => y === 1).length, 1)} percentage points.
      </Callout>

      {/* 8 */}
      <SectionHeading id="limitations">Assumptions and failure cases</SectionHeading>
      <div className="prose-lab">
        <ul>
          <li>
            <b>Linear boundary.</b> The log-odds must be linear in the features. XOR (opposite quadrants share a class) cannot be separated by any line, and the best fit is no better than chance. Adding the feature <Tex>{"x_1x_2"}</Tex> fixes this example. In general, a neural network learns such features (the next topic).
          </li>
          <li>
            <b>Class imbalance.</b> With 5% positives, predicting &ldquo;negative&rdquo; for everyone is 95% accurate and finds no positive case. Report recall, precision, balanced accuracy or the ROC/PR curve, and move the threshold. Reweighting the classes changes the intercept, and with it the calibration.
          </li>
          <li>
            <b>Separable data without a penalty.</b> If a hyperplane separates the training classes, scaling <Tex>{"(\\mathbf w, b)"}</Tex> up always lowers the loss, so no minimizer exists: <Tex>{"\\lVert\\mathbf w\\rVert \\to \\infty"}</Tex> and the probabilities collapse to 0 and 1. This happens on the real data: with all 30 features the {nTr} training tumours are separable. Without a penalty, the test log-loss is {fmt(unpen.testLogLoss, 2)} instead of {fmt(all.testLogLoss, 3)} and the Brier score {fmt(unpen.brier, 4)} instead of {fmt(all.brier, 4)}. The penalty <Tex>{"\\tfrac\\lambda2\\lVert\\mathbf w\\rVert^2"}</Tex> restores a unique, finite solution.
          </li>
          <li>
            <b>Interpreting coefficients.</b> <Tex>{"e^{w_j}"}</Tex> is an odds ratio for one unit of <Tex>{"x_j"}</Tex> with the other features held fixed. The diagnostic features are strongly correlated (radius, perimeter, area), so individual coefficients are unstable and describe association, not causation.
          </li>
        </ul>
      </div>
      <TryIt href="/labs/logistic-regression#failure-cases">XOR with and without the product feature, the accuracy paradox as the positive class shrinks, and ‖w‖ growing without bound on separable data.</TryIt>

      {/* 9 */}
      <SectionHeading id="implementation">Implementation</SectionHeading>
      <Lead>The Code Lab runs three implementations on the same seeded data and the same stratified split, and records every step.</Lead>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-left text-[14px]">
          <thead className="border-b border-line text-[12px] text-fg-3">
            <tr>
              <th className="py-2 pr-4 font-medium">Version</th>
              <th className="py-2 pr-4 font-medium">Optimizer and gradient</th>
              <th className="py-2 pr-4 font-medium">What you can inspect</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/logistic-regression?framework=numpy">
                  NumPy
                </Link>
              </td>
              <td className="py-2.5 pr-4">Gradient descent; the formula <Tex>{"X^\\top(\\mathbf p - \\mathbf y)/n + \\lambda\\mathbf w"}</Tex></td>
              <td className="py-2.5 pr-4">Split, scaling, every forward pass, loss, gradient and update, the test confusion matrix</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/logistic-regression?framework=pytorch">
                  PyTorch
                </Link>
              </td>
              <td className="py-2.5 pr-4">
                <code className={code}>BCEWithLogitsLoss</code>, autograd, SGD with weight decay
              </td>
              <td className="py-2.5 pr-4">
                <code className={code}>.grad</code> after backward (data term only), parameters after <code className={code}>step()</code>; float32
              </td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/logistic-regression?framework=sklearn">
                  scikit-learn
                </Link>
              </td>
              <td className="py-2.5 pr-4">
                <code className={code}>LogisticRegression</code> (L-BFGS, L2), untraced
              </td>
              <td className="py-2.5 pr-4">
                <code className={code}>coef_</code>, <code className={code}>intercept_</code>, <code className={code}>n_iter_</code>, test metrics, and an independent optimality check
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* 10 */}
      <SectionHeading id="exercises">Exercises</SectionHeading>
      <ol className="mt-2">
        <Exercise
          n={1}
          solution={
            <p>
              <Tex>{"\\sigma(-z) = \\frac{1}{1+e^{z}} = \\frac{e^{-z}}{e^{-z}+1} = 1 - \\sigma(z)"}</Tex>. <Tex>{"\\sigma'(z) = \\frac{e^{-z}}{(1+e^{-z})^2} = \\sigma(z)\\cdot\\frac{e^{-z}}{1+e^{-z}} = \\sigma(z)(1-\\sigma(z))"}</Tex>, largest at <Tex>{"z = 0"}</Tex>, where it is ¼.
            </p>
          }
        >
          <p>
            Show that <Tex>{"\\sigma(-z) = 1 - \\sigma(z)"}</Tex> and <Tex>{"\\sigma'(z) = \\sigma(z)(1 - \\sigma(z))"}</Tex>. Where is <Tex>{"\\sigma'"}</Tex> largest?
          </p>
        </Exercise>
        <Exercise
          n={2}
          solution={
            <p>
              At an optimum <Tex>{"\\partial L/\\partial b = \\tfrac1n\\sum_i(p_i - y_i) = 0"}</Tex>, so <Tex>{"\\sum_i p_i = \\sum_i y_i"}</Tex>: the predicted probabilities add up to the number of positives (on the training data). This is the classification analogue of residuals summing to zero in least squares. With <Tex>{"\\lambda > 0"}</Tex> it still holds, because <Tex>b</Tex> is not penalized.
            </p>
          }
        >
          <p>For a model with an intercept, what does the optimality condition for <Tex>b</Tex> say about the fitted probabilities?</p>
        </Exercise>
        <Exercise
          n={3}
          solution={
            <p>
              The odds are multiplied by <Tex>{"e^{0.7} \\approx 2.01"}</Tex> per standard deviation of the feature (the feature was standardized). The probability itself changes by a different amount at every <Tex>p</Tex>, at most by about <Tex>{"0.7/4 = 0.175"}</Tex> per standard deviation near <Tex>{"p = \\tfrac12"}</Tex>, because <Tex>{"\\sigma' \\le \\tfrac14"}</Tex>.
            </p>
          }
        >
          <p>
            A standardized feature has coefficient <Tex>{"w_j = 0.7"}</Tex>. What happens to the odds, and to the probability, when the feature increases by one standard deviation?
          </p>
        </Exercise>
        <Exercise
          n={4}
          solution={
            <p>
              Predicting positive costs <Tex>{"(1-p)\\,c_{\\mathrm{FP}}"}</Tex> in expectation, predicting negative costs <Tex>{"p\\,c_{\\mathrm{FN}}"}</Tex>. Predict positive iff <Tex>{"p\\,c_{\\mathrm{FN}} \\ge (1-p)\\,c_{\\mathrm{FP}}"}</Tex>, i.e. <Tex>{"p \\ge c_{\\mathrm{FP}}/(c_{\\mathrm{FP}}+c_{\\mathrm{FN}})"}</Tex>. With <Tex>{"c_{\\mathrm{FN}} = 10\\,c_{\\mathrm{FP}}"}</Tex>, <Tex>{"t = 1/11 \\approx 0.09"}</Tex>. This relies on calibrated probabilities.
            </p>
          }
        >
          <p>A missed malignancy costs ten times as much as a false alarm. Which threshold minimizes the expected cost, and what must be true of <Tex>p</Tex> for this to work?</p>
        </Exercise>
        <Exercise
          n={5}
          solution={
            <p>
              If <Tex>{"y_i = 1 \\Rightarrow z_i > 0"}</Tex> and <Tex>{"y_i = 0 \\Rightarrow z_i < 0"}</Tex> for some <Tex>{"(\\mathbf w, b)"}</Tex>, then every term <Tex>{"\\ell(c z_i, y_i)"}</Tex> decreases strictly towards 0 as <Tex>{"c \\to \\infty"}</Tex>. So <Tex>{"\\inf L = 0"}</Tex>, but <Tex>{"L > 0"}</Tex> for every finite parameter: no minimizer exists. With <Tex>{"\\tfrac\\lambda2\\lVert\\mathbf w\\rVert^2"}</Tex> the loss grows without bound as <Tex>{"\\lVert \\mathbf w\\rVert\\to\\infty"}</Tex>, and strict convexity gives a unique minimizer.
            </p>
          }
        >
          <p>Show that on linearly separable data the unpenalized cross-entropy has no minimizer, and that an L2 penalty fixes this.</p>
        </Exercise>
      </ol>
    </LessonLayout>
  );
}

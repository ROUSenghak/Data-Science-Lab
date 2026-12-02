import type { Metadata } from "next";
import Link from "next/link";
import { Tex, TexBlock } from "@/components/math/Tex";
import { Exercise, Figure, Lead, LessonLayout, SpecTable, TryIt } from "@/components/ui/lesson";
import { Callout, Expand, SectionHeading } from "@/components/ui/primitives";
import { fmt, texNum } from "@/lib/format";
import { tinyNetGraph } from "@/lib/ml/autograd";
import { generateXor } from "@/lib/ml/classification";
import { newton } from "@/lib/ml/logreg";
import { accuracy, forward, train } from "@/lib/ml/mlp";
import { TINY } from "@/labs/mlp/tiny";
import { MlpLayerDiagram } from "@/labs/mlp/diagrams";
import { BackpropGraph, LessonTraining } from "@/labs/mlp/LessonWidgets";

export const metadata: Metadata = {
  title: "MLP and Backpropagation",
  description: "Hidden layers as learned features, the computational graph, backpropagation in matrix form, initialization and failure cases.",
};

const link = "text-accent underline underline-offset-2";
const code = "font-mono text-[13px]";

/** XOR: the best line vs a 4-unit network (build time, same code as the playground). */
function xorResult() {
  const d = generateXor(200, 0.7, 3);
  const lin = newton(d, { lambda: 1e-3 }).model;
  const linAcc = d.X.filter((x, i) => (lin.w[0] * x[0] + lin.w[1] * x[1] + lin.b >= 0 ? 1 : 0) === d.y[i]).length / d.y.length;
  const run = train(d, { H: 4, act: "tanh", lr: 1, epochs: 400, scale: 1, seed: 2, every: 400 });
  const last = run.at(-1)!;
  return { linAcc, mlpAcc: accuracy(forward(d.X, last.model, "tanh").p, d.y) };
}

export default function MlpLesson() {
  const xor = xorResult();
  const s = TINY.samples[0];
  const g = tinyNetGraph(s.x, s.y, TINY.params, "tanh");
  const v = (x: number, d = 3) => texNum(x, d);
  const vp = (x: number, d = 3) => texNum(x, d, true);

  return (
    <LessonLayout
      topic="mlp"
      prerequisites="logistic regression, the chain rule, matrix multiplication · about 45 minutes"
      next={
        <>
          <Link href="/learn/machine-learning/logistic-regression" className="text-fg-2 hover:text-fg">
            ← Logistic regression
          </Link>
          <span className="text-fg-3">Next: convolutional networks (planned)</span>
        </>
      }
    >
      {/* 1 */}
      <SectionHeading id="problem">Why a hidden layer</SectionHeading>
      <Lead>
        Logistic regression draws one line. On XOR, where opposite quadrants share a class, the best line scores {fmt(100 * xor.linAcc, 0)}% (chance is 50%). Adding the product feature <Tex>{"x_1x_2"}</Tex> by hand fixed it. A <b className="font-medium text-fg">multilayer perceptron</b> learns such features instead: a network with 4 hidden units reaches {fmt(100 * xor.mlpAcc, 0)}% on the same points.
      </Lead>
      <div className="prose-lab">
        <p>
          The data are the same as for logistic regression: rows <Tex>{"\\mathbf x_i \\in \\mathbb R^d"}</Tex> of <Tex>{"X \\in \\mathbb R^{n\\times d}"}</Tex> and labels <Tex>{"y_i \\in \\{0, 1\\}"}</Tex>. The figures use 2-D synthetic sets (XOR, two moons, two circles) so that every hidden unit and the whole decision boundary can be drawn.
        </p>
      </div>

      {/* 2 */}
      <SectionHeading id="model">Model and specification</SectionHeading>
      <TexBlock>{"Z_1 = XW_1 + \\mathbf 1\\mathbf b_1^\\top,\\quad A_1 = \\varphi(Z_1),\\quad \\mathbf z = A_1\\mathbf w_2 + b_2,\\quad \\mathbf p = \\sigma(\\mathbf z),\\qquad L = \\frac1n\\sum_i \\big[\\log(1+e^{z_i}) - y_iz_i\\big]"}</TexBlock>
      <div className="prose-lab">
        <p>
          Read it as two models stacked. Hidden unit <Tex>j</Tex> computes a feature <Tex>{"a_j(\\mathbf x) = \\varphi(\\mathbf w_{1j}^\\top\\mathbf x + b_{1j})"}</Tex>, a soft step along one line. The output layer is logistic regression on those <Tex>H</Tex> features, with the same loss and the same <Tex>{"\\partial L/\\partial z = (p - y)/n"}</Tex>. Everything is trained jointly, so the features are chosen for the task.
        </p>
      </div>
      <SpecTable
        caption="Every quantity of a one-hidden-layer network (d inputs, H hidden units). With d = 2 and H = 4 there are 4·2 + 4 + 4 + 1 = 17 parameters."
        rows={[
          { symbol: "X,\\ \\mathbf y", name: "features, labels", shape: "\\mathbb R^{n\\times d},\\ \\{0,1\\}^n", role: "data", how: "given" },
          { symbol: "W_1,\\ \\mathbf b_1", name: "hidden-layer weights, biases", shape: "\\mathbb R^{d\\times H},\\ \\mathbb R^{H}", role: "param", how: "random start (scaled by 1/√d), then optimized" },
          { symbol: "\\mathbf w_2,\\ b_2", name: "output weights, bias", shape: "\\mathbb R^{H},\\ \\mathbb R", role: "param", how: "random start (scaled by 1/√H), then optimized" },
          { symbol: "Z_1,\\ A_1", name: "pre-activations, hidden features", shape: "\\mathbb R^{n\\times H}", role: "computed", how: "forward pass" },
          { symbol: "\\mathbf z,\\ \\mathbf p,\\ L", name: "logits, probabilities, loss", shape: "\\mathbb R^{n},\\ (0,1)^n,\\ \\mathbb R", role: "computed", how: "forward pass" },
          { symbol: "\\nabla W_1, \\dots", name: "gradients of all parameters", shape: "\\text{as the parameters}", role: "grad", how: "backward pass (backpropagation)" },
          { symbol: "H,\\ \\varphi,\\ \\eta,\\ T", name: "width, activation, learning rate, epochs", shape: "", role: "hyper", how: "chosen; also the initialization scale and seed" },
        ]}
      />
      <TexBlock>{"\\tanh(z),\\ \\tanh' = 1 - \\tanh^2 \\qquad \\operatorname{ReLU}(z) = \\max(0, z),\\ \\operatorname{ReLU}'(z) = [z > 0] \\qquad \\sigma(z),\\ \\sigma' = \\sigma(1-\\sigma)"}</TexBlock>
      <Expand title="Why the activation must be nonlinear">
        <p>
          Without <Tex>φ</Tex>, <Tex>{"\\mathbf z = XW_1\\mathbf w_2 + (\\mathbf b_1^\\top\\mathbf w_2 + b_2)"}</Tex> is again linear in <Tex>{"X"}</Tex>, with weights <Tex>{"W_1\\mathbf w_2"}</Tex>: any number of linear layers collapses into one, and XOR stays unsolvable. A network with one hidden layer and enough units can approximate any continuous function on a bounded set (universal approximation). That says nothing about how many units are needed, whether gradient descent finds them, or whether the result generalizes.
        </p>
      </Expand>

      {/* 3 */}
      <SectionHeading id="graph">Computational graph and chain rule</SectionHeading>
      <Lead>
        Write the forward pass as a graph of simple operations. The loss depends on a weight only through the nodes downstream of it, so its gradient is a product of local derivatives along that path. Reverse mode computes all of them in one sweep from the loss backwards.
      </Lead>
      <Figure title="Backpropagation through a 2-2-1 network, one sample">
        <BackpropGraph />
      </Figure>
      <div className="prose-lab">
        <p>
          The backward sweep visits every node once and reuses the gradient of the node after it, so one backward pass costs a small constant times one forward pass, whatever the number of parameters. Finite differences would need one extra forward pass per parameter. This is what <code className={code}>loss.backward()</code> does in PyTorch: the forward pass records the graph, and the backward pass walks it in reverse.
        </p>
      </div>

      {/* 4 */}
      <SectionHeading id="backprop">Backpropagation in matrix form</SectionHeading>
      <Lead>For all <Tex>n</Tex> rows at once, the same chain rule becomes four matrix products:</Lead>
      <TexBlock>{"\\boldsymbol\\delta = \\frac{\\mathbf p - \\mathbf y}{n},\\qquad \\nabla\\mathbf w_2 = A_1^\\top\\boldsymbol\\delta,\\quad \\nabla b_2 = \\textstyle\\sum_i\\delta_i,\\qquad \\Delta = (\\boldsymbol\\delta\\,\\mathbf w_2^\\top)\\odot\\varphi'(Z_1),\\qquad \\nabla W_1 = X^\\top\\Delta,\\quad \\nabla\\mathbf b_1 = \\textstyle\\sum_i\\Delta_{i\\cdot}"}</TexBlock>
      <MlpLayerDiagram />
      <div className="prose-lab">
        <ul>
          <li>
            <Tex>{"\\boldsymbol\\delta"}</Tex> is exactly the logistic-regression residual, and <Tex>{"\\nabla\\mathbf w_2"}</Tex> is the logistic-regression gradient with <Tex>{"A_1"}</Tex> in place of <Tex>X</Tex>.
          </li>
          <li>
            The error signal for the hidden layer, <Tex>Δ</Tex>, is <Tex>{"\\boldsymbol\\delta"}</Tex> sent back through the output weights and gated by <Tex>{"\\varphi'(Z_1)"}</Tex>. A saturated tanh unit or an inactive ReLU passes back (almost) nothing.
          </li>
          <li>
            The same <Tex>{"W_1"}</Tex> is applied to every row, so its gradient sums the rows&apos; contributions (<Tex>{"X^\\top\\Delta"}</Tex>). Shared weights always add their gradients.
          </li>
          <li>Shapes check the algebra: each gradient has the shape of its parameter (<Tex>{"X^\\top\\Delta"}</Tex> is <Tex>{"d\\times H"}</Tex>, like <Tex>{"W_1"}</Tex>).</li>
        </ul>
      </div>

      {/* 5 */}
      <SectionHeading id="numerical-example">One backward pass by hand</SectionHeading>
      <Lead>
        The 2-2-1 network above with tanh, on <Tex>{`\\mathbf x = (${s.x.join(", ")})`}</Tex>, <Tex>{`y = ${s.y}`}</Tex>.
      </Lead>
      <TexBlock>{`\\begin{aligned}
z_1 &= ${vp(TINY.params.w[0][0])}\\cdot${vp(s.x[0])} + ${vp(TINY.params.w[1][0])}\\cdot${vp(s.x[1])} + ${vp(TINY.params.b[0])} = ${v(g.z[0].data)}, & h_1 &= \\tanh z_1 = ${v(g.h[0].data)} \\\\
z_2 &= ${vp(TINY.params.w[0][1])}\\cdot${vp(s.x[0])} + ${vp(TINY.params.w[1][1])}\\cdot${vp(s.x[1])} + ${vp(TINY.params.b[1])} = ${v(g.z[1].data)}, & h_2 &= ${v(g.h[1].data)} \\\\
o &= ${vp(TINY.params.v[0])}\\cdot${vp(g.h[0].data)} + ${vp(TINY.params.v[1])}\\cdot${vp(g.h[1].data)} + ${vp(TINY.params.c)} = ${v(g.o.data)}, & L &= \\log(1 + e^{o}) - o = ${v(g.L.data, 4)} \\\\[4pt]
\\tfrac{\\partial L}{\\partial o} &= \\sigma(o) - 1 = ${v(g.o.grad, 4)}, & \\tfrac{\\partial L}{\\partial v_1} &= \\tfrac{\\partial L}{\\partial o}h_1 = ${v(g.v[0].grad, 4)} \\\\
\\tfrac{\\partial L}{\\partial h_1} &= \\tfrac{\\partial L}{\\partial o}v_1 = ${v(g.h[0].grad, 4)}, & \\tfrac{\\partial L}{\\partial z_1} &= \\tfrac{\\partial L}{\\partial h_1}(1 - h_1^2) = ${v(g.z[0].grad, 4)} \\\\
\\tfrac{\\partial L}{\\partial w_{11}} &= \\tfrac{\\partial L}{\\partial z_1}x_1 = ${v(g.w[0][0].grad, 4)}, & \\tfrac{\\partial L}{\\partial w_{21}} &= \\tfrac{\\partial L}{\\partial z_1}x_2 = ${v(g.w[1][0].grad, 4)}
\\end{aligned}`}</TexBlock>
      <div className="prose-lab">
        <p>
          The output is too low for a positive sample (<Tex>{`\\sigma(o) = ${v(1 / (1 + Math.exp(-g.o.data)))}`}</Tex>), so <Tex>{"\\partial L/\\partial o < 0"}</Tex>: gradient descent raises <Tex>o</Tex>, through <Tex>{"v_1"}</Tex> (its unit is positive) and through the first-layer weights. The numbers come from the site&apos;s scalar autograd engine. The tests check it against the matrix formulas above and against finite differences.
        </p>
      </div>

      {/* 6 */}
      <SectionHeading id="training">Training and hidden features</SectionHeading>
      <div className="prose-lab">
        <p>
          Training is the loop of logistic regression with a longer backward pass: forward, loss, backward, update every parameter, repeat (full batch here; mini-batches give stochastic gradients). The loss is <b>not convex</b> in the parameters. Permuting the hidden units gives the same function, so there are always many equivalent minima, and different seeds can end in different solutions. Generalization is judged on held-out points: the playground splits each set 70/30, stratified.
        </p>
      </div>
      <Figure title="XOR: four hidden units become the pieces of the boundary">
        <LessonTraining />
      </Figure>

      {/* 7 */}
      <SectionHeading id="initialization">Initialization</SectionHeading>
      <div className="prose-lab">
        <ul>
          <li>
            <b>Symmetry.</b> If two hidden units start with identical weights, they receive identical gradients and stay identical forever. All-zero weights are the extreme case: here <Tex>{"\\mathbf w_2 = 0"}</Tex> and <Tex>{"\\tanh(0) = 0"}</Tex> make every gradient exactly zero. Random initial weights break the symmetry (tested).
          </li>
          <li>
            <b>Scale.</b> With <Tex>{"W \\sim \\mathcal N(0, s^2/\\text{fan-in})"}</Tex> the variance of a pre-activation is about <Tex>{"s^2"}</Tex> times that of the inputs. If <Tex>s</Tex> is tiny, every unit is almost linear and training starts on a plateau near a saddle point. If it is large, tanh units start saturated, where <Tex>{"\\tanh' \\approx 0"}</Tex> and the first predictions are confidently wrong. <Tex>{"s = 1"}</Tex> (Xavier/LeCun; He uses <Tex>{"s = \\sqrt2"}</Tex> for ReLU) keeps signals and gradients at a stable size through the layers.
          </li>
        </ul>
      </div>
      <TryIt href="/labs/mlp#initialization">Train the same network from four initialization scales and compare the loss curves.</TryIt>

      {/* 8 */}
      <SectionHeading id="limitations">Failure cases</SectionHeading>
      <div className="prose-lab">
        <ul>
          <li>
            <b>Dead ReLUs.</b> A unit whose pre-activation is negative on every training point outputs 0 and has gradient exactly 0, so it never recovers. Large learning rates cause it. In the playground, η ≥ 10 kills several of 8 units within 50 epochs on the moons data.
          </li>
          <li>
            <b>Vanishing gradients.</b> Each layer multiplies the backward signal by <Tex>{"\\varphi'"}</Tex>, at most 1 for tanh and ¼ for σ. Saturated units and deep stacks shrink it towards zero. This is why ReLU-like activations, careful initialization and normalization matter in deep networks.
          </li>
          <li>
            <b>Non-convexity.</b> Plateaus, saddle points and different solutions for different seeds. There is no closed form and no guarantee of reaching the global minimum.
          </li>
          <li>
            <b>Overfitting.</b> More units than the data support fit the noise. Watch the test loss, not the training loss, and use regularization, early stopping or more data.
          </li>
          <li>
            <b>Learning rate.</b> The curvature is not constant (unlike linear regression), so there is no single stability limit. Too large a step oscillates or diverges; too small a step crawls across plateaus.
          </li>
        </ul>
      </div>
      <Callout title="What a hidden layer does not change">
        The output is still a probability from a logit, trained with the same cross-entropy. Thresholds, calibration, class imbalance and held-out evaluation work exactly as in logistic regression.
      </Callout>
      <TryIt href="/labs/mlp#dead-relu">Raise the learning rate of a ReLU network and count the units that die.</TryIt>

      {/* 9 */}
      <SectionHeading id="implementation">Implementation</SectionHeading>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full text-left text-[14px]">
          <thead className="border-b border-line text-[12px] text-fg-3">
            <tr>
              <th className="py-2 pr-4 font-medium">Version</th>
              <th className="py-2 pr-4 font-medium">Backward pass</th>
              <th className="py-2 pr-4 font-medium">What you can inspect</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/mlp?framework=numpy">
                  NumPy
                </Link>
              </td>
              <td className="py-2.5 pr-4">Written by hand: the four matrix products above</td>
              <td className="py-2.5 pr-4">Every layer forward and backward, every gradient, per-unit activation summaries</td>
            </tr>
            <tr>
              <td className="py-2.5 pr-4">
                <Link className={link} href="/code-lab/mlp?framework=pytorch">
                  PyTorch
                </Link>
              </td>
              <td className="py-2.5 pr-4">
                Autograd (<code className={code}>loss.backward()</code>) on <code className={code}>nn.Sequential</code>
              </td>
              <td className="py-2.5 pr-4">
                <code className={code}>.grad</code> of all four parameter tensors, checked in your browser against the NumPy formulas; float32
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* 10 */}
      <SectionHeading id="exercises">Exercises</SectionHeading>
      <ol className="mt-2">
        <Exercise n={1} solution={<p><Tex>{"dH + H + H + 1 = H(d + 2) + 1"}</Tex>. For <Tex>{"d = 2,\\ H = 8"}</Tex>: 33. Logistic regression has <Tex>{"d + 1 = 3"}</Tex>.</p>}>
          <p>
            How many parameters does a network with <Tex>d</Tex> inputs and <Tex>H</Tex> hidden units have? Compare with logistic regression.
          </p>
        </Exercise>
        <Exercise
          n={2}
          solution={
            <p>
              <Tex>{"L"}</Tex> depends on <Tex>{"W_{1,aj}"}</Tex> only through <Tex>{"Z_{1,ij} = \\sum_a X_{ia}W_{1,aj} + b_{1j}"}</Tex> for every row <Tex>i</Tex>. So <Tex>{"\\partial L/\\partial W_{1,aj} = \\sum_i \\frac{\\partial L}{\\partial Z_{1,ij}}X_{ia} = (X^\\top\\Delta)_{aj}"}</Tex>, and <Tex>{"\\frac{\\partial L}{\\partial Z_{1,ij}} = \\frac{\\partial L}{\\partial z_i}w_{2j}\\varphi'(Z_{1,ij}) = \\Delta_{ij}"}</Tex>.
            </p>
          }
        >
          <p>
            Derive <Tex>{"\\nabla W_1 = X^\\top\\Delta"}</Tex> entry by entry with the chain rule.
          </p>
        </Exercise>
        <Exercise
          n={3}
          solution={
            <p>
              If columns <Tex>j</Tex> and <Tex>k</Tex> of <Tex>{"W_1"}</Tex>, <Tex>{"b_{1j} = b_{1k}"}</Tex> and <Tex>{"w_{2j} = w_{2k}"}</Tex> are equal, then <Tex>{"Z_1"}</Tex>, <Tex>{"A_1"}</Tex> and hence <Tex>Δ</Tex> have equal columns <Tex>j, k</Tex>, so their gradients are equal and the update keeps them equal. By induction they stay equal forever: the network behaves as if it had fewer units.
            </p>
          }
        >
          <p>Show that two hidden units with identical initial parameters remain identical under gradient descent.</p>
        </Exercise>
        <Exercise
          n={4}
          solution={
            <p>
              Central differences need 2 forward passes per parameter, so about 2P forward passes for P parameters (66 for <Tex>{"H = 8"}</Tex>, millions for real networks). Backpropagation needs one forward and one backward pass, a few times the cost of one forward pass. Finite differences remain useful for <i>checking</i> a backward pass on a small network, as the tests here do.
            </p>
          }
        >
          <p>How many forward passes does a finite-difference gradient need, compared with backpropagation?</p>
        </Exercise>
      </ol>
    </LessonLayout>
  );
}

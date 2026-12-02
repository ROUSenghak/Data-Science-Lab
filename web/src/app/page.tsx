import Link from "next/link";
import { TexBlock } from "@/components/math/Tex";
import { TopicCatalogue } from "@/components/layout/TopicCatalogue";
import { texNum } from "@/lib/format";
import { generateDataset, gradient, mse } from "@/lib/ml/linreg";

/** The first gradient step on the lesson data, computed at build time by the same code the Playground runs. */
function firstStep() {
  const d = generateDataset({ n: 30, noise: 1, seed: 7 });
  const lr = 0.05;
  const g = gradient(0, 0, d);
  return { n: d.x.length, lr, loss: mse(0, 0, d), ...g, w1: -lr * g.dw, b1: -lr * g.db };
}

export default function Home() {
  const s = firstStep();
  return (
    <div className="mx-auto max-w-4xl px-4 sm:px-6">
      <section className="pt-14 pb-10">
        <h1 className="font-serif text-4xl font-semibold leading-tight tracking-tight">Data Science Lab</h1>
        <p className="mt-3 max-w-2xl text-[17px] leading-relaxed text-fg-2">
          An interactive textbook for machine learning. Each topic has a <b className="font-medium text-fg">lesson</b> that derives the method, a <b className="font-medium text-fg">playground</b> for experiments in the browser, and a <b className="font-medium text-fg">Code Lab</b> that executes real Python and replays every intermediate value.
        </p>
      </section>

      <section aria-labelledby="topics">
        <h2 id="topics" className="mb-2 text-sm font-semibold text-fg-2">
          Available topics
        </h2>
        <TopicCatalogue emphasis="learn" />
        <p className="mt-2 text-[13px] text-fg-3">
          More topics are in preparation; see the{" "}
          <Link href="/learn" className="underline underline-offset-2 hover:text-fg">
            planned curriculum
          </Link>
          .
        </p>
      </section>

      <section aria-labelledby="one-step" className="py-14">
        <h2 id="one-step" className="text-sm font-semibold text-fg-2">
          One gradient step, three ways
        </h2>
        <p className="mt-1 max-w-2xl text-[14px] text-fg-3">
          Linear regression on the lesson data (n = {s.n}), starting from w = b = 0 with η = {s.lr}. The numbers below are computed by the site&apos;s TypeScript implementation; the Code Lab runs the same lines in Python on its own NumPy-generated data, so its numbers differ.
        </p>
        <div className="mt-4 grid gap-6 md:grid-cols-3">
          <div className="min-w-0">
            <div className="text-[12px] font-medium text-fg-3">Mathematics</div>
            <TexBlock>{`\\begin{aligned} \\nabla L &= \\begin{bmatrix} ${texNum(s.dw, 3)} \\\\ ${texNum(s.db, 3)} \\end{bmatrix} \\\\ \\boldsymbol\\theta_1 &= \\boldsymbol\\theta_0 - \\eta\\nabla L = \\begin{bmatrix} ${texNum(s.w1, 3)} \\\\ ${texNum(s.b1, 3)} \\end{bmatrix} \\end{aligned}`}</TexBlock>
            <Link href="/learn/machine-learning/linear-regression#gradient-descent" className="text-[13px] text-accent hover:underline">
              Derivation in the lesson →
            </Link>
          </div>
          <div className="min-w-0">
            <div className="text-[12px] font-medium text-fg-3">Code (NumPy)</div>
            <pre className="my-3 overflow-x-auto rounded-md bg-code px-3 py-2 font-mono text-[12px] leading-relaxed text-fg">
              {`y_hat = w * x + b
residual = y_hat - y
dw = 2 * np.mean(residual * x)
db = 2 * np.mean(residual)
w = w - learning_rate * dw
b = b - learning_rate * db`}
            </pre>
            <Link href="/code-lab/linear-regression?framework=numpy" className="text-[13px] text-accent hover:underline">
              Execute and inspect in the Code Lab →
            </Link>
          </div>
          <div className="min-w-0">
            <div className="text-[12px] font-medium text-fg-3">Experiment</div>
            <p className="my-3 text-[14px] leading-relaxed text-fg-2">
              Repeat the step and the loss falls from L(θ₀) = {s.loss.toFixed(2)} towards its minimum, but only if η is below a limit set by the curvature of the loss. Find that limit, then cross it.
            </p>
            <Link href="/labs/linear-regression#gradient-descent" className="text-[13px] text-accent hover:underline">
              Open the playground →
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}

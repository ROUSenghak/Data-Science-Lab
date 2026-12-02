import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import { LogRegCodeLab } from "@/codelab/logreg/LogRegCodeLab";
import { TopicNav } from "@/components/layout/TopicNav";
import { Tex } from "@/components/math/Tex";
import { Expand } from "@/components/ui/primitives";

const ABOUT: [string, React.ReactNode][] = [
  ["What", <>Estimate <Tex>{"p(y = 1\\mid\\mathbf x) = \\sigma(\\mathbf w^\\top\\mathbf x + b)"}</Tex> by minimizing the cross-entropy on training rows, then evaluate decisions <Tex>{"p \\ge t"}</Tex> on held-out rows.</>],
  ["Why", <>The basic probabilistic classifier, and the output layer of most neural networks for binary labels.</>],
  ["How", <>NumPy runs gradient descent line by line. PyTorch gets the same gradient from autograd (<code>BCEWithLogitsLoss</code>). scikit-learn&apos;s <code>LogisticRegression</code> runs L-BFGS internally; only its results are visible, plus our own optimality check.</>],
  ["Experiment", <>Switch <code>dataset</code> to the real Breast Cancer data, lower <code>threshold</code> and compare the confusion matrices. Try the separable preset with <code>l2 = 0</code>, then <code>l2 = 0.01</code>.</>],
  [
    "Limits",
    <>
      Linear log-odds only; see the{" "}
      <Link href="/labs/logistic-regression#failure-cases" className="text-accent underline underline-offset-2">
        failure cases
      </Link>
      . The threshold is chosen on the test rows here for illustration; in a study, choose it on validation data.
    </>,
  ],
];

export const metadata: Metadata = { title: "Code Lab — Logistic regression" };

export default function LogisticRegressionCodeLabPage() {
  return (
    <div className="mx-auto max-w-[1440px] px-4 pb-16 pt-4 sm:px-6">
      <TopicNav topic="logistic-regression" current="codeLab" />
      <div className="mt-4 mb-2">
        <h1 className="font-serif text-3xl font-semibold tracking-tight">Logistic regression, executed</h1>
        <p className="mt-1 max-w-3xl text-[15px] text-fg-2">
          The same split, scaling and model in NumPy, PyTorch and scikit-learn. Code, equations and plots all read from one recorded Python execution.
        </p>
      </div>
      <p className="mb-2 text-[13px] text-fg-2">
        <b className="font-medium text-fg">Use it:</b> pick an implementation → edit the boxed numbers → <b className="font-medium text-fg">Run</b> → step with ← / →, click a step or a code line.
      </p>
      <Expand title="About this experiment: what, why, how, limits">
        <dl className="grid gap-x-4 gap-y-1.5 sm:grid-cols-[110px_minmax(0,1fr)]">
          {ABOUT.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="font-medium text-fg">{k}</dt>
              <dd className="m-0 text-fg-2">{v}</dd>
            </div>
          ))}
        </dl>
      </Expand>
      <Suspense fallback={<div className="py-16 text-center text-sm text-fg-3">Loading Code Lab…</div>}>
        <LogRegCodeLab />
      </Suspense>
    </div>
  );
}
